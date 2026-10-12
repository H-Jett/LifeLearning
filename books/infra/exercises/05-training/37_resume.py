"""CPU 训练状态序列化到 BytesIO，检查中断恢复的后续轨迹。"""
import io
import random
import torch


def create():
    model=torch.nn.Sequential(torch.nn.Linear(3,16),torch.nn.Tanh(),torch.nn.Dropout(0.3),torch.nn.Linear(16,1)).double()
    optimizer=torch.optim.Adam(model.parameters(),lr=0.01)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=2,gamma=0.8)
    return model,optimizer,scheduler


def advance(objects,cursor,x,target,steps):
    model,optimizer,scheduler=objects
    losses=[]
    for _ in range(steps):
        indices=torch.tensor([(cursor+i)%len(x) for i in range(3)])
        cursor+=3; jitter=0.01*random.random()
        optimizer.zero_grad(set_to_none=True)
        loss=(model(x[indices])-target[indices]-jitter).square().mean()
        loss.backward(); optimizer.step(); scheduler.step(); losses.append(loss.item())
    return cursor,losses


def restore(blob,optimizer_state=True):
    saved=torch.load(io.BytesIO(blob),weights_only=True)
    objects=create(); model,optimizer,scheduler=objects
    model.load_state_dict(saved['model'])
    if optimizer_state: optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    # 模型构造消耗 RNG，因此恢复放在对象创建/载入之后。
    torch.set_rng_state(saved['torch_rng']); random.setstate(saved['python_rng'])
    return objects,saved['cursor']


def main():
    torch.set_num_threads(1); torch.manual_seed(37); random.seed(37)
    generator=torch.Generator().manual_seed(370)
    x=torch.randn(12,3,dtype=torch.float64,generator=generator)
    target=torch.randn(12,1,dtype=torch.float64,generator=generator)
    original=create(); cursor,_=advance(original,0,x,target,3)
    model,optimizer,scheduler=original
    live=model.state_dict()  # 浅快照：其中 tensor 仍引用模型存储。
    before={name:value.clone() for name,value in live.items()}
    buffer=io.BytesIO()
    torch.save({'model':live,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'cursor':cursor},buffer)
    blob=buffer.getvalue()
    final_cursor,truth_losses=advance(original,cursor,x,target,5)
    assert any(not torch.equal(live[name],before[name]) for name in live)
    resumed,resumed_cursor=restore(blob)
    resumed_cursor,losses=advance(resumed,resumed_cursor,x,target,5)
    assert final_cursor==resumed_cursor and losses==truth_losses
    for a,b in zip(model.parameters(),resumed[0].parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    bad,bad_cursor=restore(blob,optimizer_state=False)
    _,bad_losses=advance(bad,bad_cursor,x,target,5)
    error=max((a-b).abs().max().item() for a,b in zip(model.parameters(),bad[0].parameters()))
    assert error>1e-6 and bad_losses!=truth_losses
    print(f'CPU float64; serialized_bytes={len(blob)}; snapshot_after_steps=3; replay_steps=5')
    print('model + Adam + scheduler + torch/Python RNG + data cursor: subsequent losses and final weights match exactly')
    print(f'without optimizer moments: final weight max_abs_error={error:.6f}; trajectory differs')
    print('live state_dict tensors changed during continued training; serialized snapshot stayed stable')
    print('BytesIO 恢复验证：不测磁盘持久性、故障注入、多机或弹性。')


if __name__=='__main__': main()
