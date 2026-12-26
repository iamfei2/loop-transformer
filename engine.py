import os,time
from pathlib import Path
def setup():
    d=int(os.environ['NPU_DIES'])
    assert 8<=d<=15 and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES']
    import torch,torch_npu
    assert torch.npu.device_count()==1
    from vllm import LLM, SamplingParams
    print('init', d,torch.npu.get_device_name(0),time.time())
    llm=LLM(model=str(Path('inputs/Qwen3-8B').resolve()),tensor_parallel_size=1,
            dtype='bfloat16', max_model_len=9216, max_num_seqs=144,
            max_num_batched_tokens=4096,gpu_memory_utilization=.78, enforce_eager=True,
            enable_prefix_caching=True,seed=812, disable_log_stats=True)
    return llm, SamplingParams
if __name__=='__main__':
    model,params=setup()
    print(model.generate(['What is 1+2? Answer:'],params(max_tokens=12,temperature=0),use_tqdm=False)[0].outputs[0].text)
    import inspect
    print(inspect.signature(model.llm_engine.add_request),inspect.signature(model.llm_engine.reset_prefix_cache))
    print('SMOKE DONE')
