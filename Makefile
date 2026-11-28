# GPU build (A100 = sm_80) and CPU build of the same source
all: tlenum tlenum_cpu heur pairidx
tlenum: tlenum.cu tl_core.cuh
	nvcc -O3 -g -lineinfo -std=c++17 -arch=sm_80 -Xcompiler -fopenmp -o tlenum tlenum.cu
tlenum_cpu: tlenum.cu tl_core.cuh
	g++ -O3 -g -march=native -fopenmp -std=c++17 -x c++ -o tlenum_cpu tlenum.cu
clean:
	rm -f tlenum tlenum_cpu heur pairidx
heur: heur.cpp
	g++ -O3 -march=native -fopenmp -std=c++17 -o heur heur.cpp
pairidx: pairidx.cpp
	g++ -O3 -march=native -fopenmp -std=c++17 -o pairidx pairidx.cpp
