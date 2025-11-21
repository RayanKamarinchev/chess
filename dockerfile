FROM pytorch/pytorch:2.9.0-cuda12.6-cudnn9-runtime

WORKDIR /chess

COPY . /chess
RUN pip install ultralytics

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]