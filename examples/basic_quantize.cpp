#include <e8q/quantizer.hpp>
#include <iostream>

int main() {
    float vector[8] = {1, 2, -1, 0, 3, 1, 0, 2};
    float query[8] = {1, 1, 0, 0, 3, 1, 0, 1};
    e8q::Quantizer codec(8, 16);
    auto code = codec.encode(vector);
    auto estimate = codec.score(codec.prepare_query(query), code);
    std::cout << code.codes.size() << " byte, squared L2 estimate " << estimate.squared_l2 << '\n';
}
