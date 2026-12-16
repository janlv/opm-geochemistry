// The lookup table's key (SplayTreeKeyCreator::createKey) and its size limit.
//
// Key. A table hit replays the change stored by the first solve whose key matched, so the key
// decides which states share a stored answer. These tests pin three properties:
//  - pyFlow D-50: a basis total or dt of exactly 0 gets ZERO_BIN and a negative one NEGATIVE_BIN,
//    stated values instead of log10(0) = -inf (or NaN) cast to int, which C++ leaves undefined.
//    They are the values the x86-64 build gave before, so the key of every call is unchanged.
//  - With a pressure bin width of 0 the key is the one before the pressure entry existed: same
//    size, same entries (results computed with the earlier key stay reproducible).
//  - With a width, pressures in one bin share the entry and pressures one bin apart do not; the
//    bins are centred on the multiples of the width, as temperature is binned on whole kelvins.
//
// Size limit. GeochemicalSolutionsManager empties every tree when the stored solutions reach the
// limit; the call that finds the table full searches an empty tree and misses.

#include <catch2/catch.hpp>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <opm/simulators/geochemistry/Core/GeoChemSolutionsManager.hpp>
#include <opm/simulators/geochemistry/SplayTree/SplayTreeKeyCreator.hpp>

namespace
{

constexpr int BINS_PER_DECADE = 100;
constexpr int NO_BASIS = 4;
constexpr int NO_MINERALS = 2;

std::vector<int> key_of(const SplayTreeKeyCreator& kc, std::vector<double> c, double dt,
                        double temperature_k, double pressure_pa)
{
    const std::vector<double> log_a_min(NO_MINERALS, -0.3);
    return kc.createKey(c.data(), dt, temperature_k, pressure_pa, log_a_min.data());
}

}  // namespace

TEST_CASE("Lookup-table key: a zero total or dt has a stated bin (D-50)")
{
    const SplayTreeKeyCreator kc(BINS_PER_DECADE, NO_BASIS, NO_MINERALS, false, false, 0.0);
    const auto key = key_of(kc, {0.0, -1.0e-3, std::nan(""), 1.0e-3}, 0.0, 300.0, 2.0e7);

    CHECK(key[0] == SplayTreeKeyCreator::ZERO_BIN);
    CHECK(key[1] == SplayTreeKeyCreator::NEGATIVE_BIN);
    CHECK(key[2] == SplayTreeKeyCreator::NEGATIVE_BIN);  // NaN
    CHECK(key[3] == -300);                               // log10(1e-3) * 100
    CHECK(key[NO_BASIS] == SplayTreeKeyCreator::ZERO_BIN);  // dt = 0, an equilibration

    // No positive double reaches the stated bins: the smallest lands far above NEGATIVE_BIN and
    // far below ZERO_BIN.
    const auto tiny = key_of(kc, {4.9e-324, 1.0, 1.0, 1.0}, 1.0, 300.0, 2.0e7);
    CHECK(tiny[0] < -30000);
    CHECK(tiny[0] > -40000);
}

TEST_CASE("Lookup-table key: width 0 leaves pressure out, a width bins it linearly")
{
    const SplayTreeKeyCreator without(BINS_PER_DECADE, NO_BASIS, NO_MINERALS, false, false, 0.0);
    const SplayTreeKeyCreator with(BINS_PER_DECADE, NO_BASIS, NO_MINERALS, false, false, 5.0);

    // Layout: basis totals, dt, temperature, [pressure], minerals.
    REQUIRE(without.keySize() == NO_BASIS + 2 + NO_MINERALS);
    REQUIRE(with.keySize() == NO_BASIS + 3 + NO_MINERALS);

    const std::vector<double> c = {1.0, 0.05, 2.0e-3, 1.0e-8};
    const auto k0 = key_of(without, c, 86400.0, 360.2, 4.3e7);
    const auto k5 = key_of(with, c, 86400.0, 360.2, 4.3e7);

    // Without the entry the pressure does not enter at all.
    CHECK(k0 == key_of(without, c, 86400.0, 360.2, 1.0e5));
    // The other entries are those of the key without pressure.
    for (int i = 0; i < NO_BASIS + 2; ++i) CHECK(k5[i] == k0[i]);
    for (int j = 0; j < NO_MINERALS; ++j) CHECK(k5[NO_BASIS + 3 + j] == k0[NO_BASIS + 2 + j]);

    // 5 bar bins centred on multiples of 5 bar: 430 bar is bin 86, [427.5, 432.5) bar.
    const int p = NO_BASIS + 2;
    CHECK(k5[p] == 86);
    CHECK(key_of(with, c, 86400.0, 360.2, 427.6e5)[p] == 86);
    CHECK(key_of(with, c, 86400.0, 360.2, 432.4e5)[p] == 86);
    CHECK(key_of(with, c, 86400.0, 360.2, 427.4e5)[p] == 85);
    CHECK(key_of(with, c, 86400.0, 360.2, 432.6e5)[p] == 87);
}

TEST_CASE("Lookup table: the trees are emptied when the stored solutions reach the limit")
{
    GeochemicalSolutionsManager manager;
    const std::vector<std::string> basis = {"Ca", "Cl", "H", "Na"};
    const std::vector<std::string> minerals = {"anhydrite", "calcite"};
    const std::size_t limit = 3;
    manager.init(BINS_PER_DECADE, basis, minerals, false, false, 0.0, limit);

    std::vector<double> values(5, 1.0);
    std::vector<double> c = {1.0e-2, 1.0e-1, 1.0, 1.0e-1};
    const std::vector<double> log_a_min(minerals.size(), 0.0);
    for (std::size_t n = 0; n < limit; ++n)
    {
        REQUIRE_FALSE(manager.tableIsFull());
        c[0] *= 2.0;  // a new key each time
        SplayTree* tree = manager.get(static_cast<int>(n % 2));
        REQUIRE(tree->SplayNewKey(manager.createKey(c.data(), 1.0, 300.0, 1.0e7, log_a_min.data())));
        tree->insertValues(static_cast<int>(n % 2), values.data());
        manager.solutionStored();
    }
    CHECK(manager.tree_totals().stored_solutions == limit);
    CHECK(manager.tableIsFull());

    manager.clearTrees();
    CHECK(manager.tableClears() == 1);
    CHECK_FALSE(manager.tableIsFull());
    CHECK(manager.tree_totals().stored_solutions == 0);
    CHECK(manager.tree_totals().trees_used == 0);
    // The emptied trees take new keys: the first key searched in an empty tree is new.
    SplayTree* tree = manager.get(0);
    CHECK(tree->SplayNewKey(manager.createKey(c.data(), 1.0, 300.0, 1.0e7, log_a_min.data())));
}

TEST_CASE("Lookup table: limit 0 means no limit")
{
    GeochemicalSolutionsManager manager;
    manager.init(BINS_PER_DECADE, {"Ca", "Cl", "H", "Na"}, {"calcite"}, false, false, 0.0, 0);
    CHECK_FALSE(manager.tableIsFull());
    CHECK(manager.tableClears() == 0);
}

TEST_CASE("Splay tree: a chain of a million nodes is freed without deep recursion")
{
    // Keys inserted in increasing order leave each old root as the left child of the new one: a
    // chain as deep as the node count. The recursive destruction this replaced needed one stack
    // frame per level.
    const int n = 1000000;
    auto tree = std::make_unique<SplayTree>(0, 1, 1);
    double value = 0.0;
    for (int i = 0; i < n; ++i)
    {
        REQUIRE(tree->SplayNewKey(std::vector<int>{i}));
        tree->insertValues(0, &value);
    }
    CHECK(tree->numberOfTreeNodes() == static_cast<std::size_t>(n) + 1);  // + the spare node
    tree.reset();  // must not overflow the stack
    SUCCEED();
}
