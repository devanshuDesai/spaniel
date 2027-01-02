#include "spaniel.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>

void measure(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("pass JPEG or PNG files in capture order");
    const auto port = std::getenv("SPANIEL_PORT");
    const auto token = std::getenv("SPANIEL_TOKEN");
    auto questions = spaniel::json::array({
        {{"id", "crew"}, {"type", "count"}, {"text", "How many workers are visible?"}}
    });
    spaniel::stream camera(questions, port ? std::stoi(port) : 8765, token ? token : "");
    try {
        for (int i = 0; i < argc - 1; ++i) {
            if (i == 3) {
                questions[0]["text"] = "How many workers are wearing orange vests?";
                std::cout << camera.replace(questions) << std::endl;
            }
            std::ifstream file(argv[i + 1], std::ios::binary);
            if (!file) throw std::runtime_error("cannot read image");
            std::string frame{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            std::cout << camera.send(frame, i * 200ULL) << std::endl;
        }
    } catch (...) {
        try { camera.close(); } catch (...) {}
        throw;
    }
    std::cout << camera.close() << std::endl;
}

int main(int argc, char** argv) {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) return 1;
    int status = 0;
    try {
        measure(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        status = 1;
    }
    curl_global_cleanup();
    return status;
}
