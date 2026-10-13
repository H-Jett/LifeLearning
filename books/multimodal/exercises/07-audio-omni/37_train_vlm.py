"""实际训练随机tiny HF CLIP+Llama：两种问题、六种场景。"""
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def make_model():
    torch.manual_seed(37)
    v=CLIPVisionConfig(image_size=32,patch_size=8,hidden_size=32,intermediate_size=64,
                      num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    t=LlamaConfig(vocab_size=16,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                  num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,pad_token_id=0)
    cfg=LlavaConfig(vision_config=v.to_dict(),text_config=t.to_dict(),image_token_index=15,
                    image_seq_length=16,vision_feature_layer=-2,vision_feature_select_strategy='default')
    cfg._attn_implementation='eager'
    m=LlavaForConditionalGeneration(cfg); m.vision_tower.requires_grad_(False)
    return m


def data(seed,repeats,brightness):
    rng=torch.Generator().manual_seed(seed); pixels=[]; questions=[]; targets=[]
    for _ in range(repeats):
        for color in range(3):
            for side in range(2):
                # 同一图配两个问题；按场景而非问题拆分。背景/位置抖动为seed独立。
                image=.02*torch.rand(3,32,32,generator=rng)
                y=int(torch.randint(6,13,(1,),generator=rng)); x=2+18*side+int(torch.randint(0,3,(1,),generator=rng))
                image[color,y:y+10,x:x+10]=brightness
                for question in (2,3):
                    pixels.append(image*2-1); questions.append(question)
                    targets.append(4+color if question==2 else 7+side)
    ids=torch.tensor([[1]+[15]*16+[q,target] for q,target in zip(questions,targets)])
    labels=torch.full_like(ids,-100); labels[:,-1]=ids[:,-1]
    return {'input_ids':ids,'pixel_values':torch.stack(pixels),'labels':labels}


@torch.inference_mode()
def evaluate(model,batch,mode='normal'):
    pixels=batch['pixel_values']
    if mode=='swapped': pixels=pixels.roll(2,0)
    if mode=='blank': pixels=torch.full_like(pixels,-1)
    model.eval()
    logits=model(input_ids=batch['input_ids'][:,:-1],pixel_values=pixels,use_cache=False).logits[:,-1]
    correct=logits.argmax(-1)==batch['labels'][:,-1]
    return [correct.float().mean().item()]+[correct[batch['input_ids'][:,-2]==q].float().mean().item() for q in (2,3)]


def main():
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'; m=make_model().to(device)
    train={k:v.to(device) for k,v in data(371,20,.9).items()}
    heldout={k:v.to(device) for k,v in data(372,10,.75).items()}
    frozen={n:p.detach().clone() for n,p in m.vision_tower.named_parameters()}
    print(f'actual {device} FP32, transformers={transformers.__version__}, random tiny CLIP+Llama; train={len(train["labels"])}, heldout={len(heldout["labels"])} questions')
    print('accuracy [overall,color,side] before:',evaluate(m,heldout))
    optimizer=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.001,weight_decay=0.)
    rng=torch.Generator().manual_seed(373); history=[]
    for step in range(800):
        m.train(); m.vision_tower.eval(); index=torch.randint(len(train['labels']),(24,),generator=rng).to(device)
        batch={k:v[index] for k,v in train.items()}
        optimizer.zero_grad(set_to_none=True); loss=m(**batch,use_cache=False).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); optimizer.step()
        history.append(loss.item())
        if step in (0,99,399,799): print(f'actual step={step+1}, answer_only_loss={loss.item():.6f}')
    for n,p in m.vision_tower.named_parameters(): assert torch.equal(p,frozen[n])
    for mode in ('normal','swapped','blank'): print(f'heldout {mode}:',evaluate(m,heldout,mode))
    assert evaluate(m,heldout)[0]>.95
    base=Path(__file__).resolve().parents[2]; artifacts=base/'.exercise-artifacts'; artifacts.mkdir(exist_ok=True)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'steps':800},artifacts/'mm37_model.pt')
    np.savez(artifacts/'mm37_history.npz',loss=np.array(history))
    print('frozen vision exact unchanged; saved ignored relative .exercise-artifacts/mm37_model.pt for chapter38')
    print('任务为受控图像属性问答，不是预训练CLIP、自然语言、真实图片或通用VLM能力。')


if __name__=='__main__': main()
