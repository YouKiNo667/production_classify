import argparse

from preprocess.process import process
from runner.evaluate import evaluate
from runner.predict import predict
from runner.train import train


def main():
    parser = argparse.ArgumentParser(description='商品标题分类')
    parser.add_argument(
        'action',
        choices=['process', 'train', 'predict', 'evaluate', 'service'],
        help='操作类型：process | train | predict | evaluate | service',
    )
    parser.add_argument(
        '--text',
        nargs='+',
        help='predict 时传入商品标题，可传多个',
    )

    args = parser.parse_args()

    if args.action == 'process':
        process()

    elif args.action == 'train':
        train()

    elif args.action == 'evaluate':
        print(evaluate())

    elif args.action == 'predict':
        predict(args.text)

    elif args.action == 'service':
        from web.app import service
        service()


if __name__ == '__main__':
    main()
