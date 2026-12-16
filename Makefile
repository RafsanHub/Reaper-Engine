# Reaper 1.1.0 Pro Build Makefile (Linux / macOS / Termux / Kaggle)
CXX      ?= g++
EMBED    := $(if $(wildcard src/embedded_net.h),-DREAPER_EMBEDDED_NET,)
CXXFLAGS := -O3 -std=c++17 -pthread -Wall -Wextra -fno-exceptions $(EMBED)
SRCS     := $(wildcard src/*.cpp)
TARGET   := reaper

all:
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

native:
	$(CXX) $(CXXFLAGS) -march=native $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)
