"""项目2骨架。只实现张量接口，不调用HF整模型forward；评分使用CPU随机tiny模型。"""


def select_features(hidden_states,layer=-2,drop_cls=True):
    """hidden_states为视觉塔各层[B,1+N,Dv]；选layer，按drop_cls返回空间特征。"""
    raise NotImplementedError('TODO 1: feature selection')


def project_features(x,w1,b1,w2,b2):
    """两层带bias的MLP：w1=[Dlm,Dv],w2=[Dlm,Dlm]，中间GELU(approximate=none)。保留梯度。"""
    raise NotImplementedError('TODO 2: projector')


def insert_features(input_ids,text_embeddings,image_features,image_token_id):
    """每batch样本恰好一张图：features=[B,N,D]；按占位位置顺序替换embedding，不修改输入。

    每个样本占位数必须等于N，否则ValueError；支持分散的占位位置。
    """
    raise NotImplementedError('TODO 3: image insertion')


def answer_loss(logits,labels):
    """logits=[B,S,V]，labels=[B,S]。shift一次、忽略-100、按有效目标数mean。

    shift后有效目标为0时ValueError；不要按全部B*S平均。
    """
    raise NotImplementedError('TODO 4: shifted answer loss')


def forward(parts,pixel_values,input_ids,attention_mask):
    """parts含vision/projector/language/embedding/head、feature_layer/drop_cls/image_token_id。

    用组件依次构建像素→特征→替换embedding→语言hidden→logits；use_cache=False。
    返回[B,S,V] logits，不生成文本；不调用HF整LLaVA forward，组件调用允许。
    """
    raise NotImplementedError('TODO 5: composed forward')
