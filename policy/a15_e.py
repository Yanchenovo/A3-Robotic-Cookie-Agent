from pathlib import Path
import json,os,time
from batch_decider import rule
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def prompt(s):
 groups={}
 for m in s['transfers']:
  key=(m['n'],m['src'],m['wide'],m['source_evidence'])
  groups.setdefault(key,[]).append([m['dst'],m['lane_room'],m['lane_used'],m['dest_evidence'],m['travel_mm']])
 data={k:v for k,v in s.items() if k!='transfers'}
 data['transfer_rows']=[[*k,v] for k,v in groups.items()]
 return [{'role':'system','content':'选择下一次饼干搬运动作。按配额装满并保护已放好的饼干。只返回合法的 {"choice":"动作ID"}。可从 observe 中选补看动作，OS 看源盒，OT1 看目标盒1。搬运 ID 格式为 M/数量/源列/目标列。transfer_rows 每行依次为数量、源列、大腕角标记、入口可见率和目的地列表。每个目的地依次为目标列、剩余容量、已见数量、空位证据和行程毫米。只选菜单列出的组合。'}, {'role':'user','content':enc(data)}]
def make_select():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    root = Path(__file__).resolve().parents[1]
    base = Path(os.getenv("A3_BASE_MODEL", root / "weights" / "Qwen3-4B-Instruct-2507")).expanduser()
    legacy = root / "weights" / "lora"
    default = legacy if (legacy / "adapter_config.json").is_file() else root / "adapters" / "sft549"
    adapter = Path(os.getenv("A3_LORA", default)).expanduser()
    if not (base / "config.json").is_file() or not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError("Set A3_BASE_MODEL and A3_LORA as described in README.md")
    dev='cuda:'+os.getenv('A15_GPU','0')
    torch.cuda.set_device(dev)
    torch.cuda.set_per_process_memory_fraction(.36)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    core=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,device_map={'':dev})
    model=PeftModel.from_pretrained(core,str(adapter),local_files_only=True).eval()
    @torch.inference_mode()
    def select(mode,api,state,jpeg,out):
        t=time.monotonic()
        allowed={m['id'] for m in state['transfers']}|set(state['observe'])
        fallback=rule(state);choice=fallback;source='single_or_empty';raw=None
        if len(allowed)>1:
            text=tok.apply_chat_template(prompt(state),tokenize=False,add_generation_prompt=True,enable_thinking=False)
            batch=tok(text,return_tensors='pt',add_special_tokens=False).to(dev)
            n=batch.input_ids.shape[1]
            if n<8192:
                y=model.generate(**batch,do_sample=False,max_new_tokens=40,pad_token_id=tok.eos_token_id)
                raw=tok.decode(y[0,n:],skip_special_tokens=True).strip()
                try:a=json.loads(raw)
                except ValueError:a=None
                if isinstance(a,dict) and isinstance(a.get('choice'),str) and a['choice'] in allowed:
                    choice=a['choice'];source='model'
                else:source='illegal_fallback'
            else:source='context_fallback'
        row=dict(i=state['turn'],state=state,choice=choice,rule_choice=fallback,decision_source=source,mode=mode,raw=raw,ms=round(1000*(time.monotonic()-t),2))
        with (Path(out)/'batch_decisions.jsonl').open('a') as f:f.write(enc(row)+'\n')
        return choice
    return select
