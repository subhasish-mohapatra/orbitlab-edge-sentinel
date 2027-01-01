FROM tm2space/aicube-base:latest

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir --index-url https://pypi.org/simple --extra-index-url https://pypi.ngc.nvidia.com -r /tmp/requirements.txt \
    && rm -rf /tmp/requirements.txt ~/.cache/pip

RUN python3 -c "import yaml, numpy, onnxruntime, rasterio; assert int(numpy.__version__.split('.')[0]) >= 2, f'numpy downgraded: {numpy.__version__}'; print('deps ok:', numpy.__version__, onnxruntime.__version__)"

WORKDIR /workspace

COPY aicube_image_loader.py /workspace/aicube_image_loader.py
COPY config/pipeline.yaml /workspace/config/pipeline.yaml
COPY src/ /workspace/src/
RUN mkdir -p /workspace/models

CMD ["python3", "-m", "src.main", "--config", "config/pipeline.yaml"]
