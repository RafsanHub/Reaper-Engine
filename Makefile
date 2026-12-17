# Reaper 2.0 GM-Killer Build Makefile (Linux / macOS / Termux / Kaggle)
CXX      ?= g++
EMBED    := $(if $(wildcard src/embedded_net.h),-DREAPER_EMBEDDED_NET,)
BASEFLAG := -O3 -std=c++17 -pthread -Wall -Wextra -fno-exceptions $(EMBED)
SRCS     := $(wildcard src/*.cpp)
TARGET   := reaper

all:
	$(CXX) $(BASEFLAG) $(SRCS) -o $(TARGET)

avx2:
	$(CXX) $(BASEFLAG) -mavx2 $(SRCS) -o $(TARGET)

native:
	$(CXX) $(BASEFLAG) -march=native $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)
