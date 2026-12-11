"""真实HF chat-template assistant mask（自拟词表）及坐标映射；无模型语义测评。"""
import torch
import transformers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast


def map_box(box,scale,crop_x,crop_y):
    x1,y1,x2,y2=box
    return [(x1*scale-crop_x),(y1*scale-crop_y),(x2*scale-crop_x),(y2*scale-crop_y)]


def main():
    torch.set_num_threads(1)
    tokens=['[UNK]','[BOS]','[SYSTEM]','[USER]','[ASSISTANT]','[END]','[IMG]',
            'use','visual','evidence','read','word','BLUE','sum','bars','4','7','11',
            'locate','box','22.4','56','112','123.2']
    backend=Tokenizer(WordLevel({word:i for i,word in enumerate(tokens)},unk_token='[UNK]'))
    backend.pre_tokenizer=WhitespaceSplit()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',bos_token='[BOS]',eos_token='[END]')
    tokenizer.chat_template="""[BOS] {% for message in messages %}[{{ message['role']|upper }}] {% if message['role']=='assistant' %}{% generation %}{{ message['content'] }} [END]{% endgeneration %} {% else %}{{ message['content'] }} [END] {% endif %}{% endfor %}"""
    messages=[{'role':'system','content':'use visual evidence'},
              {'role':'user','content':'[IMG] [IMG] read word'},
              {'role':'assistant','content':'BLUE'},
              {'role':'user','content':'sum bars 4 7'},
              {'role':'assistant','content':'11'}]
    result=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=True,return_assistant_tokens_mask=True)
    ids=torch.tensor(result['input_ids']); mask=torch.tensor(result['assistant_masks'],dtype=torch.bool)
    labels=ids.clone(); labels[~mask]=-100
    selected=tokenizer.convert_ids_to_tokens(ids[mask].tolist())
    assert selected==['BLUE','[END]','11','[END]'] and (ids==tokenizer.convert_tokens_to_ids('[IMG]')).sum()==2
    assert not (ids==tokenizer.unk_token_id).any()
    print(f'transformers={transformers.__version__}; actual PreTrainedTokenizerFast, toy whitespace vocabulary')
    print(f'expanded_tokens={tokenizer.convert_ids_to_tokens(ids.tolist())}')
    print(f'assistant_targets={selected}, count={mask.sum().item()}, after_shift={(labels[1:]!=-100).sum().item()}, image_placeholders=2')
    # 固定版本+toy whitespace tokenizer：generation内的结尾空白没有token offset。
    good_template=tokenizer.chat_template
    tokenizer.chat_template=good_template.replace('[END]{% endgeneration %}','[END] {% endgeneration %}')
    bad=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=True,return_assistant_tokens_mask=True)
    bad_tokens=tokenizer.convert_ids_to_tokens([i for i,m in zip(bad['input_ids'],bad['assistant_masks']) if m])
    assert '[USER]' in bad_tokens and len(bad_tokens)>len(selected)
    print(f'negative template trailing whitespace inside generation: target_count={len(bad_tokens)}, includes_user_marker=True; char-offset boundary regression detected')
    tokenizer.chat_template=good_template
    # 截断会变成只剩问题，不假装仍有有效监督。
    short=labels[:10]; assert not (short[1:]!=-100).any()
    print('truncate to first 10 positions: effective_targets=0; must reject/handle explicitly, not compute empty mean')
    box=[240.,100.,400.,220.]; mapped=map_box(box,.56,112.,0.)
    restored=[(mapped[0]+112)/.56,mapped[1]/.56,(mapped[2]+112)/.56,mapped[3]/.56]
    torch.testing.assert_close(torch.tensor(restored),torch.tensor(box))
    assert all(0<=coordinate<=224 for coordinate in mapped)
    edge=map_box([0.,0.,80.,100.],.56,112.,0.)
    clipped=[max(0.,min(224.,c)) for c in edge]
    assert clipped[2]<=clipped[0]
    print(f'800x400 ->448x224 ->center crop224: original_box={box}, mapped_box={mapped}, inverse_max_error={max(abs(a-b) for a,b in zip(restored,box)):.3e}')
    print(f'left edge box after crop/clipping={clipped}; empty visible region=True, old grounding answer invalid')
    values=[4,7]; expected_sum=sum(values); assert expected_sum==11
    print(f'controlled chart metadata bars={values}, derived_answer={expected_sum}; labels from supplied metadata, not model reading an actual chart')
    print('BLUE/11为受控符号目标；未运行OCR/图表模型，未使用预训练VLM词表/processor，未调用外部教师。')


if __name__=='__main__': main()
