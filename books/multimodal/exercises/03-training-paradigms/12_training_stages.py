"""CPU训练阶段契约与stale grad反例；随机三段MLP不代表VLM质量。"""
import torch


class ThreeParts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=torch.nn.Sequential(torch.nn.Linear(12,8),torch.nn.Tanh())
        self.connector=torch.nn.Linear(8,16)
        self.language=torch.nn.Linear(16,4)
    def forward(self,x): return self.language(self.connector(self.vision(x)))


def main():
    torch.manual_seed(12); torch.set_num_threads(1)
    x=torch.randn(5,12); target=torch.randn(5,4); model=ThreeParts()
    print(f'CPU stage mechanics, torch={torch.__version__}; random MLP, MSE targets')
    for stage,unfreeze in [('alignment',('connector',)),('instruction',('connector','language')),
                           ('joint',('vision','connector','language'))]:
        model.zero_grad(set_to_none=True); model.requires_grad_(False)
        for name in unfreeze: getattr(model,name).requires_grad_(True)
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,weight_decay=.01)
        before={name:p.detach().clone() for name,p in model.named_parameters()}
        loss=(model(x)-target).square().mean(); loss.backward(); optimizer.step()
        changes={name:max((p-before[f'{name}.{key}']).abs().max().item()
                          for key,p in getattr(model,name).named_parameters())
                 for name in ('vision','connector','language')}
        for name,change in changes.items(): assert (change>0)==(name in unfreeze)
        groups=[name for name,p in model.named_parameters() if p.requires_grad]
        print(f'{stage}: trainable_parameters={sum(p.numel() for p in model.parameters() if p.requires_grad)}, loss={loss.item():.6f}, update_max={changes}, optimizer_names={groups}')
    # requires_grad=False不清已有.grad；optimizer沿用时会用到旧值。
    p=torch.nn.Parameter(torch.tensor([1.]))
    optimizer=torch.optim.AdamW([p],lr=.1,weight_decay=.01)
    p.square().sum().backward(); p.requires_grad_(False)
    before=p.detach().clone(); optimizer.step(); stale_change=(p-before).abs().max().item()
    assert stale_change>0
    optimizer.zero_grad(set_to_none=True); before=p.detach().clone(); optimizer.step()
    assert torch.equal(p,before)
    print(f'freeze with stale grad: AdamW parameter_change={stale_change:.6f}; clear grad=None then step change=0 PASS')
    dropout=torch.nn.Dropout(.5).requires_grad_(False); inputs=torch.ones(64)
    dropout.train(); train_a=dropout(inputs); train_b=dropout(inputs)
    assert not torch.equal(train_a,train_b)
    dropout.eval(); assert torch.equal(dropout(inputs),dropout(inputs))
    batchnorm=torch.nn.BatchNorm1d(4).requires_grad_(False).train()
    old=batchnorm.running_mean.clone()
    with torch.no_grad(): batchnorm(torch.ones(8,4)*3)
    assert not torch.equal(batchnorm.running_mean,old)
    print(f'freeze does not set eval: dropout_train_different=True, eval_same=True; BN running_mean_change={(batchnorm.running_mean-old).abs().max().item():.6f} under no_grad')
    print('每阶段新建optimizer且先清grad；不保留跨阶段Adam状态。未评估真实对齐/SFT、灾难遗忘或收敛。')


if __name__=='__main__': main()
