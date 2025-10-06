#pragma once
#include <vector>
#include <cstdint>
void bf_match_host(const std::vector<uint8_t>& descL,
                   const std::vector<uint8_t>& descR,
                   int nL, int nR,
                   std::vector<int>& bestIdx,
                   std::vector<uint8_t>& bestDist);
