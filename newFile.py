from transformers import GPT2TokenizerFast  # or AutoTokenizer.from_pretrained("gpt2")
import torch
import json
from torch.utils.data import Dataset 
import argparse
from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import set_seed
import os

class JSONLDataset(Dataset):
    def __init__(self, file_path, split='train', test_size=1000, block_size=512):
        self.file_path = file_path
        with open(self.file_path, 'r') as f:
            lines = f.readlines()

        data = []
        for line in lines:
            try:
                d = json.loads(line)['text']
            except (json.JSONDecodeError, KeyError):
                continue
            if len(d) < 10:
                continue
            data.append(d)

        if split == 'train':
            self.data = data[:-test_size]
        else:
            self.data = data[-test_size:]
        
        self.block_size = block_size
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")


    def __len__(self):
        return len(self.data)


    def __getitem__(self, idx):
        text = self.data[idx]
        ids = self.tokenizer(text, truncation=True, max_length=self.block_size + 1)["input_ids"]
        tokens = torch.tensor(ids, dtype=torch.long)            # tokenize (what options keep it from exceeding block_size + 1?)
        x = tokens[:-1]                 # input
        y = tokens[1:]                 # target
        return x, y             # both torch.long tensors


    def get_vocab_size(self):
        return len(self.tokenizer)   # 50257


    def get_block_size(self):
        return self.block_size

def heldout_eval(model, dataset, device, max_docs = None):
    model.eval()
    n = len(dataset) if max_docs is None else min(len(dataset), max_docs)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(n):
            x, y = dataset[i]
            x = x.unsqueeze(0).to(device)
            y = y.unsqueeze(0).to(device)
            _, loss = model(x,y)
            total_loss += loss.item()*y.numel()
            total_tokens += y.numel()
    model.train()
    return total_loss/total_tokens

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', default='gpt-nano')
    parser.add_argument('--max_iters', type=int, default=150)
    parser.add_argument('--data_path', default='small.jsonl')
    parser.add_argument('--ckpt_every', type=int, default=100)
    parser.add_argument('--out_dir', default='out')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--use_swiglu', action='store_true')
    parser.add_argument('--use_rmsnorm', action='store_true')
    parser.add_argument('--use_warmup', action='store_true')
    parser.add_argument('--use_cosine', action='store_true')
    parser.add_argument('--use_rotary', action='store_true')
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--warmup_iters', type=int, default=10)
    parser.add_argument('--min_lr', type=float, default=0.0)
    parser.add_argument('--test_size', type=int, default=10)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--eval_every', type = int, default = 0)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    out_dir = args.out_dir
    ckpt_every = args.ckpt_every
    os.makedirs(out_dir, exist_ok=True)

    log_path = os.path.join(out_dir, 'losses.csv')
    train_dataset = JSONLDataset(args.data_path, split='train', test_size=args.test_size, block_size=512)
    test_dataset = JSONLDataset(args.data_path, split='test', test_size=args.test_size, block_size=512)
    
    model_config = GPT.get_default_config()
    model_config.model_type = args.model_type
    model_config.vocab_size = train_dataset.get_vocab_size()          # from the dataset
    model_config.block_size = train_dataset.get_block_size()          # from the dataset
    model_config.use_rmsnorm = args.use_rmsnorm
    model_config.use_swiglu = args.use_swiglu
    model_config.use_rotary = args.use_rotary
    model = GPT(model_config)

    train_config = Trainer.get_default_config()
    train_config.device = args.device
    train_config.batch_size = 1
    train_config.max_iters = args.max_iters
    train_config.learning_rate = args.learning_rate
    train_config.warmup_iters = args.warmup_iters
    train_config.min_lr = args.min_lr
    train_config.num_workers = args.num_workers
    train_config.use_warmup = args.use_warmup
    train_config.use_cosine = args.use_cosine
    trainer = Trainer(train_config, model, train_dataset)

    def on_batch_end(trainer):
        if trainer.iter_num % 10 == 0:
            with open(log_path, 'a') as f:
                f.write(f"{trainer.iter_num},{trainer.loss.item()},{trainer.optimizer.param_groups[0]['lr']}\n")
        if args.eval_every > 0 and trainer.iter_num % args.eval_every == 0 and trainer.iter_num > 0:
            val = heldout_eval(model, test_dataset, trainer.device, max_docs=200)
            with open(os.path.join(out_dir, 'eval.csv'), 'a') as f:
                f.write(f"{trainer.iter_num},{val}\n")
        if trainer.iter_num % ckpt_every == 0 and trainer.iter_num > 0:
            torch.save(model.state_dict(), os.path.join(out_dir, 'latest.pt'))
    trainer.set_callback('on_batch_end', on_batch_end)
    trainer.run()
    final = heldout_eval(model, test_dataset, trainer.device)
    with open(os.path.join(out_dir, 'final_eval.txt'), 'w') as f:
        f.write(f"{final}\n")
    print("final held-out NLL:", final)
    torch.save(model.state_dict(), os.path.join(out_dir, 'latest.pt'))

if __name__ == '__main__':
    main()