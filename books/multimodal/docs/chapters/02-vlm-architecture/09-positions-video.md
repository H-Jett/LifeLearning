# 第 9 章 位置编码、多图与视频：序列位置不等于时间

> 从文本世界类比：一维token序号可以表达文本顺序，但图像还需要空间坐标，视频还需要采样时刻。

## 9.1 两个位置系统

视觉塔需要知道patch的位置；LLM中的视觉向量也需要与文本、多图和时间关系兼容。
不要把视觉塔的2D位置与语言侧M-RoPE[^mrope]当成同一个接口。

[^mrope]: [M-RoPE](../../glossary.md#m-rope)

Qwen2-VL原论文将语言侧rotary通道分成时间、高度、宽度的部分。
纯文本的三个position IDs一致；图像的时间分量固定，空间分量随网格变化。[1]
Qwen2.5-VL进一步将视频时间分量与时间间隔联系，支持动态FPS。[2]
它不意味着一个向量的全部通道各自使用三个角度；具体分段由实现/config定义。[3]

```mermaid
flowchart LR
    A["原始帧/图片"] --> P["预处理grid THW"] --> V["视觉塔空间表征/merge"] --> I["语言序列中的视觉位置"]
    S["采样时间/interval"] --> I
    T["文本与图像边界顺序"] --> I --> R["语言侧M-RoPE IDs"]
```

本章只运行固定HF位置生成接口，不运行视觉/语言前向或视频解码。

## 9.2 多图：局部坐标与全局偏移同时存在

两张图按顺序插入，每张图都有自己的grid与对应placeholder数量。
本章实际调用transformers4.55.2 `Qwen2_5_VLModel.get_rope_index`，
image/video/start/end IDs为自拟小词表，spatial merge2。[3]
原始grid分别(1,4,4)、(1,2,4)，合并后的视觉位置数分别4和2。

第一张图视觉块从base=2开始，其三轴位置为：

| 局部patch位置 | T | H | W |
|---|---:|---:|---:|
| (0,0) | 2 | 2 | 2 |
| (0,1) | 2 | 2 | 3 |
| (1,0) | 2 | 3 | 2 |
| (1,1) | 2 | 3 | 3 |

后续文本从这块最大position+1继续；第二张图相应带自己的偏移。
完整13位置输入最大ID为10，接口返回 `rope_delta=max_id+1-seq_len=-2`。
它说明位置坐标跨度与真实序列位置数不同，不是删除了两个token。
decode仍需要实际KV/cache位置与相应position offset；本章没有验证生成路径。

不应每图都无条件从0重新计数，也不能把grid按面积排序后忘记对应输入顺序。
占位数量匹配只是最低约束：两个相同尺寸图交换顺序，shape可能仍完全正确。

## 9.3 视频的三种“长度”

区分原始duration、选出的frame数和temporal patch形成的grid_t。
timestamp描述物理时间；frame index只描述选中帧的顺序。
若采样速率变化，不能仍把相邻frame IDs解释为固定一秒。
Qwen2.5-VL报告将时间位置与间隔关联，使不同FPS的时间表达更一致。[2]

在均匀时间网格教学公式下：

```text
relative_time_id[j] = integer(j * seconds_per_temporal_grid * tokens_per_second)
```

这是编码坐标，不是新增这么多个token。
本章显式tokens_per_second=4、video grid=(3,4,4)，merge后每个时间格4个位置，共12个视觉位置。
2秒间隔期望相对时间为0、8、16；相同时间格内4个空间位置共享时间ID。
非均匀采样应核对接口能否表达逐帧timestamp，不能把平均FPS套给不规则帧序列。

## 9.4 固定版本的0.5秒反例

论文设计与接口实际行为必须分别验证。
在**transformers4.55.2**源码中，`second_per_grid_t`先按`torch.arange`的整数dtype转换，再参与乘法。[3]
本机直接调用该接口得到：

| 秒/时间格 | float间隔公式 | 实际相对时间IDs |
|---|---|---|
| 0.5 | [0,2,4] | [0,0,0] |
| 1.0 | [0,4,8] | [0,4,8] |
| 2.0 | [0,8,16] | [0,8,16] |

0.5先被截成0。这是本章固定版本、传入路径的源码与实测结果，
不是M-RoPE理论性质，也不推断所有版本/后端都有同样问题。
本章保留实际日志，没有修第三方库或把“期望公式”伪装成模型输出。
升级后应重新核对；本练习针对该版本的断言可能需要调整。

纯文本输入则实测三个轴都为[0,1,2,3]，delta=0。
这个检查支持位置接口退化到文本的一维编号，不是完整模型logit等价测试。

## 9.5 采样也会丢掉事件

8秒教学时间线只取8个bin中心：0.5、1.5、…、7.5秒。
若事件只在[3.1,3.2)存在，没有选中任何事件帧；后续模型再强也看不到该观察。
这是实际运行的几何检查，未生成或解码真实视频，也没有统计实际事件召回率。

均匀采样提供覆盖，事件/场景变化采样可调整关注区域；
该取舍需要任务定义、解码成本与召回评测，不给所有视频通用的最佳FPS。
重复帧、尾帧补齐和错误timestamp也应记录，不能只看最终token数。

## 9.6 接口验收顺序

先保留图/帧顺序和timestamp，再核对grid、merge后的视觉数、placeholder与三轴position。
检查多图偏移、padding有效区和rope_delta后，才验收cache/generation及任务结果。
本章random small model只是提供真实方法实例；没有权重、质量、解码或速度结论。

## 9.7 思考题

1. rope_delta=-2为什么不表示少了两个token？
2. 时间ID增大8，是否表示插入8个视觉token？
3. 为什么必须分别核对论文公式与实际接口的dtype转换？
4. 采样miss和模型没识别出来分别怎样定位？

> 📖 **参考答案**：[Q1](../../qa/09-positions-video-qa.md#q1) · [Q2](../../qa/09-positions-video-qa.md#q2) · [Q3](../../qa/09-positions-video-qa.md#q3) · [Q4](../../qa/09-positions-video-qa.md#q4)

## 9.8 一手资料

查阅日期：2026-10-12。位置设计与具体实现跨论文/固定源码核对；整数截断反例同时由源码与本机接口支持。

1. [Qwen2-VL原论文§2.1](https://arxiv.org/html/2409.12191v2)：M-RoPE三轴与混合位置。
2. [Qwen2.5-VL报告§2.1.2–3](https://arxiv.org/html/2502.13923v1)：动态FPS与时间对齐。
3. [transformers v4.55.2 Qwen2.5-VL](https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)：get_rope_index、时间dtype与delta。

## 9.9 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 09`，CPU、无需权重，固定接口版本见日志。

<!-- CODE:exercises/02-vlm-architecture/09_positions_video.py START -->
```python
"""固定HF Qwen2.5-VL真实位置接口；重点检查多图偏移与时间间隔实现。"""
import torch
import transformers
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig,Qwen2_5_VLVisionConfig,Qwen2_5_VLTextConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel


def main():
    torch.manual_seed(9); torch.set_num_threads(1)
    vision=Qwen2_5_VLVisionConfig(depth=1,hidden_size=32,intermediate_size=64,num_heads=4,
                                 out_hidden_size=24,window_size=56,fullatt_block_indexes=[0],tokens_per_second=4)
    text=Qwen2_5_VLTextConfig(vocab_size=64,hidden_size=24,intermediate_size=48,
                             num_hidden_layers=1,num_attention_heads=3,num_key_value_heads=1,
                             max_position_embeddings=128,rope_scaling={'type':'mrope','mrope_section':[1,1,2]})
    cfg=Qwen2_5_VLConfig(text_config=text.to_dict(),vision_config=vision.to_dict(),
                        image_token_id=63,video_token_id=62,vision_start_token_id=61,vision_end_token_id=60)
    model=Qwen2_5_VLModel(cfg).eval()
    print(f'CPU position interface, transformers={transformers.__version__}; random small model, no vision/language forward')
    ids=torch.tensor([[1,61,63,63,63,63,60,7,61,63,63,60,8]])
    grids=torch.tensor([[1,4,4],[1,2,4]])
    positions,delta=model.get_rope_index(ids,image_grid_thw=grids,attention_mask=torch.ones_like(ids))
    expected=torch.tensor([[[0,1,2,2,2,2,4,5,6,7,7,9,10]],
                           [[0,1,2,2,3,3,4,5,6,7,7,9,10]],
                           [[0,1,2,3,2,3,4,5,6,7,8,9,10]]])
    assert torch.equal(positions,expected) and delta.item()==-2
    print(f'multi-image grids={grids.tolist()}, expanded_positions_THW={positions[:,0].tolist()}, rope_delta={delta.item()}; independent integer expectation PASS')
    plain=torch.tensor([[1,7,8,9]])
    plain_pos,plain_delta=model.get_rope_index(plain,attention_mask=torch.ones_like(plain))
    assert torch.equal(plain_pos,torch.arange(4).reshape(1,1,4).expand(3,1,4)) and plain_delta.item()==0
    print('text only: all three axes=[0,1,2,3], rope_delta=0 PASS')
    video_ids=torch.tensor([[1,61]+[62]*12+[60,7]])
    video_grid=torch.tensor([[3,4,4]])
    for seconds in (.5,1.,2.):
        pos,d=model.get_rope_index(video_ids,video_grid_thw=video_grid,
                                   second_per_grid_ts=torch.tensor([seconds]),attention_mask=torch.ones_like(video_ids))
        relative=pos[0,0,2:14]-2
        actual=relative.reshape(3,4)[:,0]
        intended=(torch.arange(3)*seconds*4).long()
        # 固定版本在乘法前按arange的整数dtype转换seconds；显式记录，而非悄悄修库。
        source_behavior=torch.arange(3)*int(seconds)*4
        assert torch.equal(actual,source_behavior)
        print(f'video second_per_grid={seconds}: actual_relative_time={actual.tolist()}, float_interval_formula={intended.tolist()}, same={torch.equal(actual,intended)}, rope_delta={d.item()}')
    print('v4.55.2该接口0.5秒间隔在整数转换中变0；这不是时间编码的普遍规律，也没有修库/评估视频能力。')
    duration=8.; samples=8
    uniform=(torch.arange(samples)+.5)*duration/samples
    event=(uniform>=3.1)&(uniform<3.2)
    assert not event.any()
    print(f'synthetic sampling times={uniform.tolist()}; event=[3.1,3.2) missed={not event.any().item()}; geometric example, no real video decoding')


if __name__=='__main__': main()
```
<!-- CODE:exercises/02-vlm-architecture/09_positions_video.py END -->

<!-- OUTPUT:exercises/02-vlm-architecture/outputs/09_positions_video.txt START -->
```text
CPU position interface, transformers=4.55.2; random small model, no vision/language forward
multi-image grids=[[1, 4, 4], [1, 2, 4]], expanded_positions_THW=[[0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 7, 9, 10], [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 9, 10], [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9, 10]], rope_delta=-2; independent integer expectation PASS
text only: all three axes=[0,1,2,3], rope_delta=0 PASS
video second_per_grid=0.5: actual_relative_time=[0, 0, 0], float_interval_formula=[0, 2, 4], same=False, rope_delta=-10
video second_per_grid=1.0: actual_relative_time=[0, 4, 8], float_interval_formula=[0, 4, 8], same=True, rope_delta=-3
video second_per_grid=2.0: actual_relative_time=[0, 8, 16], float_interval_formula=[0, 8, 16], same=True, rope_delta=5
v4.55.2该接口0.5秒间隔在整数转换中变0；这不是时间编码的普遍规律，也没有修库/评估视频能力。
synthetic sampling times=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]; event=[3.1,3.2) missed=True; geometric example, no real video decoding
```
<!-- OUTPUT:exercises/02-vlm-architecture/outputs/09_positions_video.txt END -->
