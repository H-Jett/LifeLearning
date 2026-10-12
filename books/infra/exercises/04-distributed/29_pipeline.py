"""两个 CPU/Gloo 进程，手动 fill-drain 传激活与梯度；不测吞吐。"""
from datetime import timedelta
import socket
import subprocess
import sys
import torch
import torch.distributed as dist


def worker(rank, port):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank, world_size=2, timeout=timedelta(seconds=30))
    torch.manual_seed(29)
    x = torch.randn(7, 3, dtype=torch.float64)
    target = torch.randn(7, 2, dtype=torch.float64)
    reference = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2)).double()
    full_loss = (reference(x)-target).square().mean()
    full_loss.backward()
    source = reference[0] if rank == 0 else reference[2]
    stage = torch.nn.Linear(3, 5).double() if rank == 0 else torch.nn.Linear(5, 2).double()
    stage.load_state_dict(source.state_dict())
    boundaries = [(0, 2), (2, 4), (4, 7)]
    retained = []
    for begin, end in boundaries:
        if rank == 0:
            activation = torch.tanh(stage(x[begin:end]))
            dist.send(activation.detach().contiguous(), dst=1)
            retained.append(activation)
        else:
            activation = torch.empty(end-begin, 5, dtype=torch.float64)
            dist.recv(activation, src=0)
            activation.requires_grad_(True)
            # sum / 全局元素数：处理最后一个不等大的 micro-batch。
            loss = (stage(activation)-target[begin:end]).square().sum()/target.numel()
            retained.append((activation, loss))
    for saved in reversed(retained):
        if rank == 1:
            activation, loss = saved
            loss.backward()
            dist.send(activation.grad.contiguous(), dst=0)
        else:
            gradient = torch.empty_like(saved)
            dist.recv(gradient, src=1)
            saved.backward(gradient)
    error = max((p.grad-q.grad).abs().max().item() for p, q in zip(stage.parameters(), source.parameters()))
    for p, q in zip(stage.parameters(), source.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-12, atol=1e-12)
    torch.optim.SGD(stage.parameters(), lr=0.01).step()
    torch.optim.SGD(source.parameters(), lr=0.01).step()
    for p, q in zip(stage.parameters(), source.parameters()):
        torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-12)
    print(f'rank={rank}: gradient max_abs_error={error:.3e}; one SGD step matches full model', flush=True)
    dist.destroy_process_group()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]), int(sys.argv[3])); return
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
    print('CPU/Gloo 2 stages, float64, micro-batch sizes=[2, 2, 3], fill-drain', flush=True)
    children = [subprocess.Popen([sys.executable, __file__, '--worker', str(rank), str(port)]) for rank in range(2)]
    statuses = [child.wait() for child in children]
    if statuses != [0, 0]:
        raise RuntimeError(f'worker exit={statuses}')
    for m in (1, 4, 16):
        print(f'ideal model only: stages=4, microbatches={m}, useful_fraction={m/(m+3):.4f}')
    print('真实进程功能对照；未运行框架 PP 调度器、1F1B、GPU 或吞吐测试。')


if __name__ == '__main__':
    main()
