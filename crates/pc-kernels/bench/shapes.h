// The base conversions kbench times, and the row map of its transforms (device word i = i, NttArgs.roff): one entry for every
// row a case launches, not one per prime. Until 23 December the map had the 128 entries of the prime ids, and the forward
// transforms of "chain 3 x 10 -> 48" (144 rows) and "4 x 10 -> 51" (204) read past it, into the next table: rows 128, 129 ...
// ran in place on rows 0, 1 ... beside the right ones. emu/rows.cpp runs those launches on the CPU.
#pragma once
#include <vector>
#ifndef KB_ROW_IDS
#define KB_ROW_IDS 256
#endif
struct ConvShape {
    int jobs, ns, nt, kind;
    bool fuse = false;
    constexpr bool chain() const { return jobs <= 4 && !fuse; }  // also timed between its transforms
};
constexpr ConvShape CONV_SHAPES[] = {{1, 13, 13, 0}, {2, 10, 32, 0}, {1, 10, 48, 0}, {3, 10, 48, 0}, {4, 10, 51, 0}, {8, 10, 26, 0}, {2, 13, 30, 13}, {2, 15, 32, 15}, {2, 15, 48, 15}, {2, 13, 6, 13}, {2, 13, 11, 13}, {2, 13, 27, 13}, {2, 13, 49, 13}, {16, 13, 8, 13}, {16, 13, 17, 13}, {1, 1, 12, 0}, {1, 2, 12, 0}, {1, 3, 10, 3}, {2, 4, 13, 4}};
constexpr bool row_ids_fit() {
    for (const ConvShape& c : CONV_SHAPES)
        if (c.chain() && (c.jobs * c.nt > KB_ROW_IDS || c.jobs * c.ns > KB_ROW_IDS)) return false;
    return true;
}
