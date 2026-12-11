"""独立评分：LoRA解析式、CE/梯度、packing与真实tiny HF LLaVA训练。"""
import argparse
import copy
import importlib.util
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def load(path):
    spec=importlib.util.spec_from_file_location('reader_sft',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def close(a,b): torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)


def check_lora(reader):
    torch.manual_seed(30)
    x=torch.randn(2,3,5,dtype=torch.float64,requires_grad=True)
    w=torch.randn(7,5,dtype=torch.float64); bias=torch.randn(7,dtype=torch.float64)
    a=torch.randn(2,5,dtype=torch.float64,requires_grad=True)
    b=torch.randn(7,2,dtype=torch.float64,requires_grad=True)
    out=reader.lora_forward(x,w,bias,a,b,6.)
    # 合并权重的独立解析式，不重复低秩两次乘法。
    ref=F.linear(x,w+3*(b@a),bias)
    close(out,ref)
    for lhs,rhs in zip(torch.autograd.grad(out.square().sum(),(x,a,b),retain_graph=True),
                       torch.autograd.grad(ref.square().sum(),(x,a,b))): close(lhs,rhs)
    close(reader.lora_forward(x.detach(),w,None,a.detach(),torch.zeros_like(b),6.),F.linear(x.detach(),w))


def check_loss(reader):
    torch.manual_seed(31)
    logits=torch.randn(2,8,9,dtype=torch.float64,requires_grad=True)
    labels=torch.full((2,8),-100); labels[0,-2:]=torch.tensor([3,4]); labels[1,-5:]=torch.arange(1,6)
    got=reader.token_loss(logits,labels)
    # 从log_softmax按目标逐项取值，独立于cross_entropy接口。
    logp=logits[:,:-1].log_softmax(-1); shifted=labels[:,1:]; valid=shifted!=-100
    ref=-logp[valid].gather(1,shifted[valid].unsqueeze(1)).sum()/7
    close(got,ref)
    close(torch.autograd.grad(got,logits,retain_graph=True)[0],torch.autograd.grad(ref,logits)[0])
    try: reader.token_loss(logits,torch.full_like(labels,-100))
    except ValueError: pass
    else: raise AssertionError('empty target must raise ValueError')


def check_pack(reader):
    for lengths in ([3,7,2],[1],[1,1,4]):
        cu,pos,allowed=reader.pack_metadata(lengths)
        assert cu.dtype==torch.int32 and pos.dtype==torch.int64 and allowed.dtype==torch.bool
        expected=[0]
        for length in lengths: expected.append(expected[-1]+length)
        assert cu.tolist()==expected and pos.tolist()==[i for n in lengths for i in range(n)]
        assert allowed.shape==(sum(lengths),sum(lengths))
        for i in range(sum(lengths)):
            for j in range(sum(lengths)):
                same=any(lo<=j<=i<hi for lo,hi in zip(expected[:-1],expected[1:]))
                assert allowed[i,j].item()==same
    for bad in ([],[0,2],[-1]):
        try: reader.pack_metadata(bad)
        except ValueError: pass
        else: raise AssertionError('invalid lengths must raise ValueError')


class ReaderHead(nn.Module):
    def __init__(self,base,reader):
        super().__init__(); self.base=base; self.lora=reader.lora_forward
        self.a=nn.Parameter(torch.randn(4,32)*.02)
        self.b=nn.Parameter(torch.zeros(8,4))
    def forward(self,x):
        return self.lora(x,self.base.weight,None,self.a,self.b,4.)


def make_model(reader):
    torch.manual_seed(32)
    vision=CLIPVisionConfig(image_size=16,patch_size=8,hidden_size=16,intermediate_size=32,
                           num_hidden_layers=2,num_attention_heads=2,attention_dropout=0.)
    language=LlamaConfig(vocab_size=8,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                         num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32,pad_token_id=0)
    config=LlavaConfig(vision_config=vision.to_dict(),text_config=language.to_dict(),image_token_index=7,
                      image_seq_length=4,vision_feature_layer=-2,vision_feature_select_strategy='default')
    config._attn_implementation='eager'
    model=LlavaForConditionalGeneration(config)
    model.requires_grad_(False); model.multi_modal_projector.requires_grad_(True)
    model.lm_head=ReaderHead(model.lm_head,reader)
    return model


def batch(seed,brightness):
    # 合成RGB像素经简单[-1,1]映射；不冒充预训练CLIP的processor。
    generator=torch.Generator().manual_seed(seed)
    palette=torch.eye(3)[:,:,None,None].expand(-1,-1,16,16)
    pixels=(palette*brightness+.015*torch.rand(3,3,16,16,generator=generator)).clamp(0,1)*2-1
    ids=torch.tensor([[1,7,7,7,7,2,label] for label in [4,5,6]])
    labels=torch.full_like(ids,-100); labels[:,-1]=ids[:,-1]
    return {'input_ids':ids,'pixel_values':pixels,'attention_mask':torch.ones_like(ids),
            'labels':labels,'use_cache':False}


def accuracy(model,data,shift_image=False):
    model.eval()
    with torch.no_grad():
        out=model(input_ids=data['input_ids'][:,:-1],
                  pixel_values=data['pixel_values'].roll(1,0) if shift_image else data['pixel_values'],
                  attention_mask=data['attention_mask'][:,:-1],use_cache=False).logits[:,-1]
    return (out.argmax(-1)==data['labels'][:,-1]).float().mean().item()


def check_update(reader):
    model=make_model(reader); ref=copy.deepcopy(model); data=batch(33,.9)
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    ref.train(); optimizer=torch.optim.SGD((p for p in ref.parameters() if p.requires_grad),lr=.2)
    optimizer.zero_grad(); loss=ref(**data).loss; loss.backward(); optimizer.step()
    history=reader.train(model,[data],1,.2)
    assert len(history)==1 and abs(history[0]-loss.detach().item())<1e-5
    changed=False
    for (name,p),(other,q) in zip(model.named_parameters(),ref.named_parameters()):
        assert name==other; close(p,q)
        if not p.requires_grad: assert torch.equal(p,before[name]),f'frozen changed: {name}'
        else: changed=changed or not torch.equal(p,before[name])
    assert changed,'no trainable parameter updated'


def check_learning(reader):
    model=make_model(reader); train=batch(34,.9); heldout=batch(35,.75)
    before=accuracy(model,heldout)
    frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    history=reader.train(model,[train],200,.05)
    assert len(history)==200 and all(torch.isfinite(torch.tensor(history)))
    after=accuracy(model,heldout); wrong=accuracy(model,heldout,True)
    print(f'    actual tiny HF: before={before:.3f}, after={after:.3f}, wrong_image={wrong:.3f}, first_loss={history[0]:.6f}, last_loss={history[-1]:.6f}')
    assert after==1. and wrong<after and history[-1]<.1
    assert history[-1]<history[0]
    for name,p in model.named_parameters():
        if name in frozen: assert torch.equal(p,frozen[name]),f'frozen changed: {name}'
    print('    controlled 3-color heldout, not general VLM ability or pretrained LoRA evaluation')


def score(reader):
    torch.set_num_threads(1); total=0
    checks=[('LoRA formula/gradients',check_lora),('answer loss/gradients',check_loss),
            ('packing metadata',check_pack),('one SGD update/freeze',check_update),('controlled visual learning',check_learning)]
    for name,check in checks:
        try: check(reader)
        except Exception as error: print(f'❌ {name}: {type(error).__name__}: {error}')
        else: total+=20; print(f'✅ {name}: 20/20')
    print(f'Score: {total}/100'); return 0 if total==100 else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--solution',default=str(Path(__file__).with_name('sft.py')))
    args=parser.parse_args(); sys.exit(score(load(args.solution)))
