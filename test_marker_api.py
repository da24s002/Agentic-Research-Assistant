from marker.convert import convert_single_pdf
from marker.models import load_all_models

print("Loading models...")
model_lst = load_all_models()
print("Converting PDF...")
full_text, images, out_meta = convert_single_pdf("local_papers/NODE.pdf", model_lst)
print(full_text[:500])
