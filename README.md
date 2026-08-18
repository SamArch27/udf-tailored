# UDF Pipelining

SQL queries often invoke Python UDFs, which compose functionality through library calls. However, composition involves costly materialization, and data copies,
as database systems cannot optimize across abstraction boundaries. We aim to explore how database systems can leverage pipelining to optimize across
abstraction boundaries and pipeline data processing within UDFs to substantially improve the performance of UDF-centric analytical query processing.

## Building HiPy 

Using Python 3.12, CMake, and a C++20 compiler, run the following commands:

```sh
# 1. Python side: install the compiler and its deps
python3 -m venv venv && source venv/bin/activate
pip install -e .            # runs setup.py; installs the `hipy` package
pip install -r requirements.txt   # pins exact numpy/pandas versions used by the codegen

# 2. Let pyarrow expose its C++ libs/headers for linking
python -c "import pyarrow; pyarrow.create_library_symlinks()"

# 3. Configure the C++ "standalone" project HiPy compiles generated code into
cd cppbackend
touch standalone.cpp                     # placeholder, HiPy overwrites it each run
cmake -B build-release -DPYTHON_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release .
cd ..

# 4. Point HiPy at that build dir (compiler.py/interpreter.py read these env vars)
export HIPY_STANDALONE_SOURCE=$(pwd)/cppbackend
export HIPY_STANDALONE_BUILD=$(pwd)/cppbackend/build-release
export PYTHONPATH=".:$PYTHONPATH"

# 5. Run the test suite (each test end-to-end compiles a HiPy fn to C++ and runs it)
pytest test

# 6. To run the standalone binary by itself you can run
cmake --build ./cppbackend/build-release/ --target standalone
```
