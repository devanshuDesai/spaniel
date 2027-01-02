#include "spaniel.hpp"

#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iterator>

using spaniel::json;

#ifdef NDEBUG
#error Run this test with assertions enabled
#endif

template <typename Call>
void lost(Call call) {
    try {
        call();
        throw std::runtime_error("expected a truncated reply");
    } catch (const json::parse_error&) {
        // tests/native_smoke.py has already committed the operation.
    }
}

void recover() {
    std::ifstream file(std::getenv("SPANIEL_TEST_FRAME"), std::ios::binary);
    std::string image{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    auto qs = json::parse(R"([{"id":"red","text":"Red?","filter":{"votes":3}}])");
    spaniel::stream camera(qs, std::stoi(std::getenv("SPANIEL_PORT")), std::getenv("SPANIEL_TOKEN"));
    auto send = [&](int i) { return camera.send(image, i * 200ULL); };
    lost([&] { send(0); });
    auto first = send(0);
    assert(first.at("seq") == 0 && first.at("changes").empty());
    lost([&] { send(1); });
    qs.push_back({{"id", "blue"}, {"text", "Blue?"}});
    lost([&] { camera.replace(qs); });
    try {
        send(2);
        throw std::runtime_error("expected version conflict");
    } catch (const spaniel::api_error& error) {
        assert(error.details.at("code") == "version_conflict");
    }
    auto current = camera.refresh();
    assert(current.at("version") == 2 && current.at("next_seq") == 2);
    assert(current.at("questions").at(1).at("id") == "blue");
    assert(send(2).at("changes").at(0).at("id") == "red");
    assert(camera.replace(current.at("questions")).at("version") == 2);
    lost([&] { send(3); });
    assert(camera.disconnect().at("seq") == 4);
    assert(send(4).at("seq") == 4);
    lost([&] { send(5); });
    qs.erase(1);
    camera.replace(qs);
    auto last = send(6);
    assert(last.at("seq") == 6 && last.at("version") == 3);
    camera.close();
}

int main() {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) return 1;
    recover();
    curl_global_cleanup();
}
