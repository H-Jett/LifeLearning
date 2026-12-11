"""独立HF tiny LLaVA与解析CE评分；TODO骨架预期0分，非零退出。"""
import argparse
import importlib.util
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def make_model(size):
    vision=CLIPVisionConfig(image_size=size,patch_size=8,hidden_size=32,intermediate_size=64,
                           num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    language=LlamaConfig(vocab_size=64,hidden_size=48,intermediate_size=96,num_hidden_layers=2,
                         num_attention_heads=6,num_key_value_heads=2,max_position_embeddings=128,
                         pad_token_id=0,attention_dropout=0.)
    cfg=LlavaConfig(vision_config=vision.to_dict(),text_config=language.to_dict(),image_token_index=63,
                    image_seq_length=(size//8)**2,vision_feature_layer=-2,vision_feature_select_strategy='default')
    return LlavaForConditionalGeneration(cfg).eval()


def grade(student):
    torch.manual_seed(2026); torch.set_num_threads(1)
    results=[]
    def score(name,fn):
        try: fn()
        except Exception as error:
            print(f'❌ {name}: {type(error).__name__}: {error}'); results.append(False)
        else: print(f'✅ {name}'); results.append(True)
    model=make_model(16); pixels=torch.randn(2,3,16,16)
    hidden=model.vision_tower(pixels,output_hidden_states=True).hidden_states
    def selection():
        for layer in (-1,-2,0):
            for drop in (True,False):
                want=hidden[layer][:,1:] if drop else hidden[layer]
                torch.testing.assert_close(student.select_features(hidden,layer,drop),want)
    score('1 选层/CLS (20)',selection)
    p=model.multi_modal_projector; features=hidden[-2][:,1:].detach().requires_grad_()
    def projection():
        got=student.project_features(features,p.linear_1.weight,p.linear_1.bias,p.linear_2.weight,p.linear_2.bias)
        want=p(features); torch.testing.assert_close(got,want,rtol=1e-5,atol=1e-6)
        up=torch.randn_like(got)
        actual=torch.autograd.grad((got*up).sum(),features,retain_graph=True)[0]
        expected=torch.autograd.grad((want*up).sum(),features)[0]
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    score('2 MLP输出/输入梯度 (20)',projection)
    ids=torch.tensor([[1,63,7,63,8,63,9,63],[1,7,63,63,8,63,63,9]])
    embeds=model.get_input_embeddings()(ids).detach(); images=torch.randn(2,4,48)
    def insertion():
        original=embeds.clone(); got=student.insert_features(ids,embeds,images,63)
        expected=embeds.clone()
        for row in range(2): expected[row,ids[row]==63]=images[row]
        torch.testing.assert_close(got,expected); assert torch.equal(embeds,original)
        bad=ids.clone(); bad[0,1]=4
        try: student.insert_features(bad,embeds,images,63)
        except ValueError: pass
        else: raise AssertionError('per-sample count mismatch must raise ValueError')
    score('3 分散占位/不修改输入/错数拒绝 (20)',insertion)
    def loss():
        logits=torch.randn(2,8,64,requires_grad=True)
        labels=torch.full((2,8),-100,dtype=torch.long); labels[0,6:]=torch.tensor([8,9]); labels[1,5:]=torch.tensor([7,8,9])
        expected=F.cross_entropy(logits[:,:-1].reshape(-1,64),labels[:,1:].reshape(-1),ignore_index=-100)
        actual=student.answer_loss(logits,labels); torch.testing.assert_close(actual,expected)
        ga=torch.autograd.grad(actual,logits,retain_graph=True)[0]; ge=torch.autograd.grad(expected,logits)[0]
        torch.testing.assert_close(ga,ge)
        try: student.answer_loss(logits,torch.full_like(labels,-100))
        except ValueError: pass
        else: raise AssertionError('empty targets must raise ValueError')
    score('4 shift/有效目标分母/梯度/空目标拒绝 (20)',loss)
    def composed():
        for size in (16,24):
            m=make_model(size); n=(size//8)**2
            local_ids=torch.tensor([[1]+[63]*n+[7,8,9]])
            mask=torch.ones_like(local_ids); px=torch.randn(1,3,size,size)
            parts=dict(vision=m.vision_tower,projector=m.multi_modal_projector,language=m.language_model,
                       embedding=m.get_input_embeddings(),head=m.lm_head,feature_layer=-2,drop_cls=True,image_token_id=63)
            want=m(input_ids=local_ids,pixel_values=px,attention_mask=mask,use_cache=False).logits
            got=student.forward(parts,px,local_ids,mask)
            torch.testing.assert_close(got,want,rtol=1e-5,atol=1e-6)
    score('5 两种配置整体logits对齐HF (20)',composed)
    points=20*sum(results); print(f'得分 {points}/100；transformers={transformers.__version__}；CPU随机tiny模型，无质量评测。')
    return 0 if all(results) else 1


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--solution',default='mini_vlm.py')
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('student',Path(args.solution))
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    raise SystemExit(grade(module))


if __name__=='__main__': main()
