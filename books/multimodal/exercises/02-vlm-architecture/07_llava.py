"""随机tiny HF LLaVA：手工接入等价、answer-only loss、两种冻结策略。"""
import torch
import torch.nn.functional as F
import transformers
from transformers import CLIPVisionConfig,LlamaConfig,LlavaConfig,LlavaForConditionalGeneration


def main():
    torch.manual_seed(7); torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    vision=CLIPVisionConfig(image_size=16,patch_size=8,hidden_size=32,intermediate_size=64,
                           num_hidden_layers=2,num_attention_heads=4,attention_dropout=0.)
    text=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                     num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                     attention_dropout=0.,pad_token_id=0)
    config=LlavaConfig(vision_config=vision.to_dict(),text_config=text.to_dict(),
                       image_token_index=63,image_seq_length=4,vision_feature_layer=-2,
                       vision_feature_select_strategy='default')
    model=LlavaForConditionalGeneration(config).to(device).eval()
    ids=torch.tensor([[1,63,63,63,63,7,8,9]],device=device)
    attention=torch.ones_like(ids); labels=torch.full_like(ids,-100); labels[:,6:]=ids[:,6:]
    pixels=torch.randn(1,3,16,16,device=device)
    with torch.no_grad():
        output=model(input_ids=ids,pixel_values=pixels,attention_mask=attention,labels=labels,use_cache=False)
        tower=model.vision_tower(pixels,output_hidden_states=True)
        patches=tower.hidden_states[-2][:,1:]
        projected=model.multi_modal_projector(patches)
        embedded=model.get_input_embeddings()(ids).clone(); embedded[:,1:5]=projected
        hidden=model.language_model(inputs_embeds=embedded,attention_mask=attention,use_cache=False).last_hidden_state
        independent=model.lm_head(hidden)
        torch.testing.assert_close(output.logits,independent,rtol=1e-5,atol=1e-6)
        independent_loss=F.cross_entropy(independent[:,:-1].reshape(-1,64),labels[:,1:].reshape(-1),ignore_index=-100)
        torch.testing.assert_close(output.loss,independent_loss)
        print(f'device={device}, transformers={transformers.__version__}; random tiny CLIP+Llama, no weights downloaded')
        print(f'vision sequence={list(tower.last_hidden_state.shape)}, selected_patches={list(patches.shape)}, projected={list(projected.shape)}, logits={list(output.logits.shape)}')
        print(f'manual insertion logits max_error={(output.logits-independent).abs().max().item():.3e}; shifted answer-only CE={output.loss.item():.6f}; effective_targets={(labels[:,1:]!=-100).sum().item()}')
    for stage in ('projector_only','projector_plus_language'):
        model.requires_grad_(False); model.multi_modal_projector.requires_grad_(True)
        if stage=='projector_plus_language':
            model.language_model.requires_grad_(True); model.lm_head.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        before={name:p.detach().clone() for name,p in model.named_parameters()}
        optimizer=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.01)
        model(input_ids=ids,pixel_values=pixels,attention_mask=attention,labels=labels,use_cache=False).loss.backward()
        projection_norm=sum(p.grad.float().square().sum() for p in model.multi_modal_projector.parameters()).sqrt().item()
        assert projection_norm>0 and all(p.grad is None for p in model.vision_tower.parameters())
        has_language_grad=any(p.grad is not None for p in model.language_model.parameters())
        assert has_language_grad==(stage=='projector_plus_language')
        optimizer.step()
        changes={name:(p-before[name]).abs().max().item() for name,p in model.named_parameters()}
        visual_change=max(v for k,v in changes.items() if k.startswith('model.vision_tower.'))
        projection_change=max(v for k,v in changes.items() if k.startswith('model.multi_modal_projector.'))
        language_change=max(v for k,v in changes.items() if k.startswith('model.language_model.') or k.startswith('lm_head.'))
        assert visual_change==0 and projection_change>0
        assert (language_change>0)==(stage=='projector_plus_language')
        print(f'{stage}: projector_grad_norm={projection_norm:.6f}; update_max vision={visual_change:.3e}, projector={projection_change:.3e}, language/head={language_change:.3e}')
    bad=ids.clone(); bad[:,4]=6
    try: model(input_ids=bad,pixel_values=pixels,use_cache=False)
    except ValueError as error:
        assert 'Image features and image tokens do not match' in str(error)
        print('placeholder 3 vs features 4: explicit mismatch rejected PASS')
    else: raise AssertionError('mismatched placeholders accepted')
    print('只验证接入、mask和更新范围；不是预训练LLaVA、真实caption训练或指令理解质量复现。')


if __name__=='__main__': main()
