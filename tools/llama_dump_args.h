#pragma once
#include <string>
#include <vector>

struct DumpArgs {
    std::string model_path;
    std::string ids_path;
    std::string outdir;
    std::vector<std::string> filters;
};

inline bool parse_dump_args(int argc, char ** argv, DumpArgs & out, std::string & error) {
    if (argc < 5) {
        error = "usage";
        return false;
    }
    out.model_path = argv[1];
    out.ids_path = argv[2];
    out.outdir = argv[3];
    out.filters.clear();
    if (out.model_path.empty() || out.ids_path.empty() || out.outdir.empty()) {
        error = "empty path argument";
        return false;
    }
    for (int i = 4; i < argc; ++i) {
        std::string filter = argv[i];
        if (filter.empty()) {
            error = "empty NAME_SUBSTR filter";
            return false;
        }
        out.filters.push_back(std::move(filter));
    }
    return true;
}
