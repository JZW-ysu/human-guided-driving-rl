"""Minimal entry point. Viewing/checking never starts training."""
from pathlib import Path
import argparse
import hashlib
import json


def check_files():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    problems=[]
    for item in manifest['files']:
        path=root/item['path']
        if not path.is_file():problems.append('Missing: '+item['path'])
        elif hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            problems.append('Changed: '+item['path'])
    if problems:
        raise SystemExit('\n'.join(problems))
    print(f'OK: {len(manifest["files"])} delivered files verified; no training or evaluation executed.')


def main():
    parser=argparse.ArgumentParser(description='BC/CQL: view, verify, evaluate or explicitly train')
    sub=parser.add_subparsers(dest='command')
    sub.add_parser('check',help='Read-only SHA256 verification of delivered files')
    ui=sub.add_parser('dashboard',help='Open the read-only visualization webpage')
    ui.add_argument('--port',type=int,default=8501)
    ui.add_argument('--headless',action='store_true')
    evaluate=sub.add_parser('evaluate',aliases=['evaluate-checkpoint'],help='Evaluate an existing model without training')
    evaluate.add_argument('--checkpoint',required=True)
    evaluate.add_argument('--output',required=True)
    evaluate.add_argument('--split',choices=['validation','test'],default='validation')
    evaluate.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    evaluate.add_argument('--run-name')
    train=sub.add_parser('train',help='Explicitly start/resume training; never invoked by the dashboard')
    train.add_argument('--algo',choices=['bc','cql'],required=True)
    train.add_argument('--seed',type=int,default=0)
    train.add_argument('--steps',type=int,default=105000)
    train.add_argument('--batch-size',type=int,default=256)
    train.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    train.add_argument('--threads',type=int,default=2)
    train.add_argument('--resume',action='store_true')
    train.add_argument('--output',required=True,help='Use a new results directory to protect delivered models')
    train.add_argument('--eval-every',type=int,default=10000)
    train.add_argument('--eval-split',choices=['validation','test'],default='validation')
    train.add_argument('--eval-device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    if args.command is None:
        parser.print_help()
    elif args.command=='check':
        check_files()
    elif args.command=='dashboard':
        from 启动可视化 import launch
        raise SystemExit(launch(args.port,args.headless))
    elif args.command in ('evaluate','evaluate-checkpoint'):
        from src.checkpoint_evaluation import evaluate_checkpoint
        evaluate_checkpoint(args.checkpoint,args.output,args.split,args.device,args.run_name)
    elif args.command=='train':
        from src.experiment import train as run_train
        run_train(args.algo,args.seed,args.steps,args.batch_size,args.device,args.threads,
                  args.resume,args.output,args.eval_every,args.eval_split,args.eval_device)


if __name__=='__main__':
    main()
