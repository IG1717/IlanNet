CC = gcc
CFLAGS = -Wall -Wextra -std=c11 -g
SRCS = src/main.c src/layer.c src/network.c src/data.c
HDRS = src/layer.h src/network.h src/data.h

nn: $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) -o nn $(SRCS) -lm

clean:
	rm -rf nn nn.dSYM

.PHONY: clean
