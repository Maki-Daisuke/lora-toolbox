# We use pytorch-2.0, because basicsr causes ModuleNotFoundError with newer versions of pytorch.
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

WORKDIR /root
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update                                        && \
    apt-get install -y wget libgl1-mesa-glx libglib2.0-0  && \
    apt-get clean                                         && \
    apt-get autoremove                                    && \
    rm -rf /var/lib/apt/lists/*

COPY upscale.py requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

VOLUME [ "/input", "/output" ]
ENTRYPOINT [ "/root/upscale.py" ]
