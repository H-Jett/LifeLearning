"""CPU人口目标优化：SFT拟合示范分布，KL约束奖励目标可独立求精确解。"""
import torch


def main():
    torch.set_num_threads(1); torch.manual_seed(13); dtype=torch.float64
    teacher=torch.tensor([.8,.1,.1],dtype=dtype); reward=torch.tensor([0.,1.,2.],dtype=dtype)
    theta=torch.nn.Parameter(torch.zeros(3,dtype=dtype)); opt=torch.optim.Adam([theta],lr=.1)
    for _ in range(500):
        loss=-(teacher*theta.log_softmax(0)).sum(); opt.zero_grad(); loss.backward(); opt.step()
    sft=theta.softmax(0).detach(); assert (sft-teacher).abs().max()<1e-8
    print(f'actual CPU population SFT: probabilities={sft.tolist()}, declared_expected_quality={(sft*reward).sum().item():.6f}')
    for beta in (.2,.5,2.):
        logits=torch.nn.Parameter(teacher.log().clone())
        optimizer=torch.optim.LBFGS([logits],max_iter=300,tolerance_grad=1e-12,
                                    tolerance_change=1e-16,line_search_fn='strong_wolfe')
        def closure():
            logp=logits.log_softmax(0); p=logp.exp()
            loss=-(p*reward).sum()+beta*(p*(logp-teacher.log())).sum()
            optimizer.zero_grad(); loss.backward(); return loss
        optimizer.step(closure)
        p=logits.softmax(0).detach(); exact=(teacher.log()+reward/beta).softmax(0)
        error=(p-exact).abs().max().item(); assert error<1e-7
        kl=(p*(p.log()-teacher.log())).sum().item()
        print(f'actual exact-expectation reward optimization beta={beta}: probs={p.tolist()}, reward={(p*reward).sum().item():.6f}, new_reference_KL={kl:.6f}, vs_closed_form_max_error={error:.3e}')
    print('三动作质量数字与示范分布为自定；无语言模型、人类偏好、在线rollout或SFT/RL通用优劣结论。')


if __name__=='__main__': main()
