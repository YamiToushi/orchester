FROM ubuntu:22.04

RUN apt-get update && apt-get install -y \
    dotnet-sdk-8.0 \
    nodejs \
    npm \
    default-mysql-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /sandbox

CMD ["bash"]
