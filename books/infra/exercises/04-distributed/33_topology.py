"""只读查询 GPU 拓扑与 P2P 能力；不修改硬件或 NCCL 系统配置。"""
import re
import subprocess
import torch


def read_matrix(arguments):
    result = subprocess.run(['nvidia-smi', *arguments], capture_output=True, text=True, check=True)
    lines = re.sub(r'\x1b\[[0-9;]*m', '', result.stdout).splitlines()
    header = next(line for line in lines if 'GPU0' in line)
    labels = re.findall(r'GPU\d+', header)
    rows = {}
    for line in lines:
        fields = line.split()
        if fields and fields[0] in labels:
            rows[fields[0]] = fields[1:1+len(labels)]
    assert len(rows)==len(labels) and all(len(row)==len(labels) for row in rows.values())
    for i, label in enumerate(labels):
        assert rows[label][i]=='X'
        for j, other in enumerate(labels):
            assert rows[label][j]==rows[other][i]
    # 仅输出 GPU 矩阵，不归档 CPU affinity、主机名、UUID 或 NIC 标识。
    print(' '.join(['GPU', *labels]))
    for label in labels:
        print(' '.join([label, *rows[label]]))
    return labels, rows


def main():
    print('nvidia-smi topo -m: physical GPU matrix')
    labels, rows = read_matrix(['topo', '-m'])
    codes = sorted({cell for row in rows.values() for cell in row if cell!='X'})
    print(f'observed off-diagonal path codes={codes}')
    print('nvidia-smi topo -p2p r: read capability, not transfer performance')
    read_matrix(['topo', '-p2p', 'r'])
    print(f'visible CUDA devices={torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        for j in range(i+1, torch.cuda.device_count()):
            print(f'visible pair {i}->{j}: peer_access={torch.cuda.can_device_access_peer(i,j)}; reverse={torch.cuda.can_device_access_peer(j,i)}')
    print('拓扑标签和 P2P 能力不证明 NCCL 选用该路径；未测多机、rail、IB 或 NVSHMEM。')


if __name__=='__main__': main()
