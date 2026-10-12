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
