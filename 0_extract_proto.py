# Extract proto from existing BPE LMDB
import argparse
import lmdb
import numpy as np
import sys
import os

# 核心依赖：你们内部环境独有的 Protobuf 结构定义
try:
    from proto.lmdb_pb2 import ASRProto
except ImportError:
    print("Error: 找不到 proto.lmdb_pb2。")
    print("请确保你激活了正确的 conda/系统环境，或者 proto 文件夹在你的运行路径下！")
    sys.exit(1)

def extract_tokens_from_lmdb(lmdb_path, output_txt_path):
    print(f"Reading LMDB: {lmdb_path}")
    
    is_subdir = True
    if os.path.isfile(lmdb_path) or lmdb_path.endswith('.mdb'):
        is_subdir = False

    try:
        # map_size 设大一点防止内存映射报错，这与你们原脚本保持一致
        env = lmdb.open(lmdb_path, map_size=1099511627776, readonly=True, lock=False, subdir=is_subdir)
    except Exception as e:
        print(f"Failed to open LMDB: {e}")
        sys.exit(1)

    count = 0
    os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)

    with env.begin(write=False) as txn, open(output_txt_path, 'w', encoding='utf-8') as wf:
        cursor = txn.cursor()
        for key, value in cursor:
            # 1. 实例化一个 ASRProto 对象
            datum = ASRProto()
            # 2. 从二进制 value 中反序列化数据
            datum.ParseFromString(value)
            
            # 3. 提取音频 ID (wavid)
            wavid = datum.name
            
            # 4. 提取 token 序列 (还原为 int32 的 numpy 数组)
            label = np.frombuffer(datum.data, dtype=np.int32)
            label_str = [str(x) for x in label]
            
            # 5. 按照 1_bbpe2mlf.py 能够识别的格式写入中间 txt 文件
            wf.write(f"*/{wavid}.lab\n")
            wf.write('\n'.join(label_str) + '\n.\n')
            
            count += 1
            if count % 10000 == 0:
                print(f"  ... Extracted {count} entries ...")

    env.close()
    print(f"Extraction complete! Total {count} entries saved to: {output_txt_path}")

def main():
    parser = argparse.ArgumentParser(description="Extract Whisper tokens from proto-serialized LMDB.")
    parser.add_argument("--input_lmdb", required=True, help="Path to the input .mdb file")
    parser.add_argument("--output_txt", required=True, help="Path to save the extracted tokens (.txt)")

    args = parser.parse_args()
    extract_tokens_from_lmdb(args.input_lmdb, args.output_txt)

if __name__ == "__main__":
    main()