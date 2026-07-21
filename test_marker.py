from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict

converter = PdfConverter(artifact_dict=create_model_dict(), config={"mode": "fast"})
rendered = converter("local_papers/NODE.pdf")
print(rendered.markdown[:100])
