"""项目3骨架：填写实现。只下载库，不需要预训练权重；参考解答不入库。"""


def lora_forward(x,weight,bias,a,b,alpha):
    """base Linear加LoRA；weight[out,in], a[rank,in], b[out,rank]。

    输出base(x)+(alpha/rank)*x@a.T@b.T；保持输入及adapter梯度。
    bias可为None；支持输入任意前导维。不要原地修改任何输入。
    """
    raise NotImplementedError('TODO: LoRA forward')


def token_loss(logits,labels):
    """[B,S,V]与[B,S]：shift一次，忽略-100，按有效目标平均。

    全部shift后目标被忽略时抛ValueError；保留logits梯度。
    """
    raise NotImplementedError('TODO: answer-only loss')


def pack_metadata(lengths):
    """正整数段长 -> (cu_seqlens, positions, allowed)。

    返回CPU tensor：累计长度int32含首0，逐段重置位置int64，
    [sum,sum] bool段内因果允许矩阵。拒绝空列表/非正长度。
    这里只验收语义，不验收加速kernel；图像映射由调用方保留。
    """
    raise NotImplementedError('TODO: boundaries and mask')


def train(model,batches,steps,lr):
    """在CPU训练所给model，返回每步更新前loss的Python float列表。

    model(**batch).loss是已定义的标量损失。调用model.train()，
    对requires_grad参数创建新SGD(lr=lr, momentum=0, weight_decay=0)。
    顺序循环batches共steps步，每步zero_grad/backward/step；
    不修改冻结参数、不用随机重排、梯度累积、裁剪或隐含调度。
    该固定契约便于独立验收，生产优化器选择另作实验。
    """
    raise NotImplementedError('TODO: reproducible training loop')
