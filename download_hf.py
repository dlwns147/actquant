import argparse
from huggingface_hub import snapshot_download


def give_to_owner(path):
    """11-11 (user): downloaded models belong to us, not root. Docker jobs run this as root; hand the model folder (and its org folder)
    to the owner of /SSD (= /home/leesangjun/SSD, i.e. leesangjun:usercl). No-op when run as the user."""
    import os
    if os.geteuid() != 0 or not os.path.isdir(path):
        return
    st = os.stat('/SSD' if os.path.isdir('/SSD') else os.path.dirname(os.path.dirname(os.path.dirname(path))))
    os.lchown(os.path.dirname(path), st.st_uid, st.st_gid)
    for root, dirs, files in os.walk(path):
        os.lchown(root, st.st_uid, st.st_gid)
        for f in files:
            os.lchown(os.path.join(root, f), st.st_uid, st.st_gid)

def main(args):
    print(f'model_path : {args.model_path}, model_name : {args.model_name}')
    # Slim snapshot: skip .pth / consolidated / original/ shards that some repos
    # ship alongside safetensors. Keeps weights, configs, and tokenizers only.
    # gpt-oss repos in particular ship both MXFP4 (top-level) and BF16 (original/)
    # safetensors, plus a metal/model.bin — the ignore list keeps only the
    # vLLM-loadable MXFP4 top-level shards.
    allow_patterns = [
        "*.safetensors",
        "*.safetensors.index.json",
        "*.bin",
        "*.bin.index.json",
        "*.json",
        "*.txt",
        "tokenizer*",
        "*.model",
        "*.tiktoken",
        "*.jinja",       # chat_template.jinja (gpt-oss/granite/Qwen3-Next 는 별도 파일로 배포)
    ]
    ignore_patterns = [
        "original/*",
        "metal/*",
        "*.gguf",
        "*.pth",
        "consolidated.*",
    ]
    if args.full:
        allow_patterns = None
        ignore_patterns = None
    snapshot_download(
        repo_id=f'{args.model_path}/{args.model_name}',
        local_dir=f"/SSD/huggingface/{args.model_path}/{args.model_name}",
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )
    give_to_owner(f"/SSD/huggingface/{args.model_path}/{args.model_name}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='',
                        help='file path to supernet weights')
    parser.add_argument('--model_name', type=str, default='',
                        help='file path to supernet weights')
    parser.add_argument('--full', action='store_true',
                        help='download every file in the repo (default: skip .pth / consolidated / original)')


    cfgs = parser.parse_args()
    main(cfgs)
