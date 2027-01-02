#pragma once

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace spaniel {
using json = nlohmann::json;

struct api_error : std::runtime_error {
    long status;
    json details;

    api_error(long code, const json& error)
        : std::runtime_error("spaniel: HTTP " + std::to_string(code) + " " +
                             error.at("code").get<std::string>() + ": " + error.at("message").get<std::string>()),
          status(code), details(error) {}
};

// Single-writer HTTP stream. Initialize libcurl before construction.
// Call close() explicitly to collect any unresolved temporal verdict.
class stream {
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> http_{curl_easy_init(), curl_easy_cleanup};
    std::string url_, token_;
    std::uint64_t seq_, version_;
    std::optional<json> end_;

    static size_t receive(char* bytes, size_t size, size_t count, void* destination) noexcept {
        try {
            static_cast<std::string*>(destination)->append(bytes, size * count);
            return size * count;
        } catch (...) {
            return 0;
        }
    }

    static void check(CURLcode code) {
        if (code != CURLE_OK) throw std::runtime_error(curl_easy_strerror(code));
    }

    void adopt(const json& reply, const char* next) {
        const auto sequence = reply.at(next).get<std::uint64_t>();
        version_ = reply.at("version").get<std::uint64_t>();
        seq_ = sequence;
    }

    json request(const char* method, const std::string& path, const std::string& mime = {}, std::string_view data = {}) {
        if (end_) throw std::logic_error("stream is closed");
        std::string reply;
        std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers{nullptr, curl_slist_free_all};
        auto append = [&](const std::string& field) {
            auto next = curl_slist_append(headers.get(), field.c_str());
            if (!next) throw std::bad_alloc();
            headers.release();
            headers.reset(next);
        };
        if (!token_.empty()) append("Authorization: Bearer " + token_);
        if (!mime.empty()) append("Content-Type: " + mime);
        auto handle = http_.get();
        curl_easy_reset(handle);
        check(curl_easy_setopt(handle, CURLOPT_URL, (url_ + path).c_str()));
        check(curl_easy_setopt(handle, CURLOPT_PROXY, ""));
        check(curl_easy_setopt(handle, CURLOPT_TIMEOUT, 120L));
        check(curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L));
        check(curl_easy_setopt(handle, CURLOPT_HTTPHEADER, headers.get()));
        check(curl_easy_setopt(handle, CURLOPT_CUSTOMREQUEST, method));
        if (!mime.empty()) {
            check(curl_easy_setopt(handle, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(data.size())));
            check(curl_easy_setopt(handle, CURLOPT_POSTFIELDS, data.empty() ? "" : data.data()));
        }
        check(curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, &receive));
        check(curl_easy_setopt(handle, CURLOPT_WRITEDATA, &reply));
        check(curl_easy_perform(handle));
        long status = 0;
        check(curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &status));
        auto body = json::parse(reply);
        if (status / 100 != 2) throw api_error(status, body.at("error"));
        return body;
    }

public:
    explicit stream(const json& questions, int port = 8765, std::string token = {})
        : url_("http://127.0.0.1:" + std::to_string(port) + "/v1/streams"), token_(std::move(token)) {
        if (!http_) throw std::runtime_error("could not initialize libcurl");
        if (port < 1 || port > 65535) throw std::invalid_argument("invalid port");
        if (token_.find_first_of("\r\n\0", 0, 3) != std::string::npos) throw std::invalid_argument("invalid token");
        auto created = request("POST", "", "application/json", json{{"questions", questions}}.dump());
        url_ += "/" + created.at("id").get<std::string>();
        adopt(created, "next_seq");
    }

    // Omit time_ms for the server clock. Retry a lost reply with identical arguments.
    json send(std::string_view image, std::optional<std::uint64_t> time_ms = {}, bool gap = false) {
        auto path = "/frames?seq=" + std::to_string(seq_) + "&version=" + std::to_string(version_);
        if (time_ms) path += "&time_ms=" + std::to_string(*time_ms);
        if (gap) path += "&gap=true";
        auto result = request("POST", path, image.substr(0, 4) == "\x89PNG" ? "image/png" : "image/jpeg", image);
        ++seq_;
        return result;
    }

    // Return current metadata and adopt its counters, skipping unacknowledged frame results.
    json refresh() {
        auto current = request("GET", "");
        adopt(current, "next_seq");
        return current;
    }

    json replace(const json& questions) {
        auto body = json{{"questions", questions}, {"version", version_}};
        auto result = request("PUT", "/questions", "application/json", body.dump());
        adopt(result, "seq");
        return result;
    }

    json disconnect() {
        auto result = request("POST", "/gap?version=" + std::to_string(version_));
        adopt(result, "seq");
        return result;
    }

    json close() {
        if (!end_) end_ = request("DELETE", "");
        return *end_;
    }
};
}  // namespace spaniel
