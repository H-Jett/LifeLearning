"""项目5：手写DDPM。函数参考实现不入库，评分器提供小网络与合成数据。"""


def schedule(steps,beta_start,beta_end):
    """CPU float64返回(beta,alpha,alpha_bar)，长度steps+1，下标0为0/1/1。

    beta_1..T等距；拒绝steps<1、非0<start<=end<1。
    """
    raise NotImplementedError('TODO: schedule')


def q_sample(x0,t,noise,alpha_bar):
    """x0/noise同shape [B,...]，t为[B]整数；按闭式构造xt，保留x0梯度。

    alpha_bar位于相同device；按batch广播累计系数，不执行完整前向链。
    """
    raise NotImplementedError('TODO: forward noise')


def ddpm_step(xt,t,epsilon,beta,alpha,alpha_bar,noise):
    """全batch同一标量t在1..T，返回x_(t-1)，固定posterior_small方差。

    噪声预测均值；t=1不加noise。无clip、额外guidance或改变schedule。
    """
    raise NotImplementedError('TODO: reverse step')


def train(model,images,beta,alpha,alpha_bar,steps,lr):
    """返回每步更新前noise MSE的float列表，训练所给随机模型。

    新Adam(lr)，默认betas/eps、weight_decay=0；model.train()。
    每步按此顺序：torch.randint选128张图（有放回）、torch.randint抽128个
    t∈[1,T]、torch.randn_like抽noise；q_sample；model(xt,t)；mean MSE；
    zero_grad(set_to_none=True)、backward、step。使用images.device及dtype。
    固定顺序用于一步独立验收，不加scheduler/clip/累积，不读取评分器的采样答案。
    """
    raise NotImplementedError('TODO: train noise predictor')
