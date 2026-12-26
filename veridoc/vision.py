"""Resource-bounded, local pretrained vision-language inference."""
from pathlib import Path
from .security import verify_manifest
import time
import psutil

from .core import pages, profile


class VisionModel:
    def __init__(self, checkpoint):
        checkpoint=Path(checkpoint)
        if not checkpoint.is_dir() or not (checkpoint/"config.json").is_file():
            raise ValueError("A local Transformers vision-language checkpoint directory is required")
        if (checkpoint/"manifest.json").is_file():
            verify_manifest(checkpoint)
        weights=sum(item.stat().st_size for item in checkpoint.glob("*.safetensors"))
        if not weights:
            raise ValueError("Local safetensors model weights are required")
        if weights*3>psutil.virtual_memory().available:
            raise ValueError("Insufficient available RAM for this checkpoint")
        import torch
        from transformers import AutoModelForMultimodalLM,AutoProcessor
        torch.set_num_threads(min(4,torch.get_num_threads()))
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForMultimodalLM.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False,
                                                            use_safetensors=True,dtype=torch.float32).eval()

    def propose(self,image,question,max_tokens=48):
        start=time.perf_counter()
        image=image.copy()
        image.thumbnail((768,768))
        messages=[{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":question}]}]
        batch=self.processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,
                                                  return_dict=True,return_tensors="pt",do_image_splitting=False)
        with self.torch.inference_mode():
            output=self.model.generate(**batch,max_new_tokens=max_tokens,do_sample=False)
        if not self.model.config.is_encoder_decoder:
            output=output[:,batch["input_ids"].shape[-1]:]
        return {"proposal":self.processor.batch_decode(output,skip_special_tokens=True)[0].strip(),
                "seconds":time.perf_counter()-start,"status":"unverified_visual_proposal"}


def understand(path,checkpoint,question,profile_name="smoke"):
    model=VisionModel(checkpoint)
    results=[]
    for index,(image,_) in enumerate(pages(path,profile(profile_name)),1):
        results.append({"page":index,**model.propose(image,question)})
    return results
