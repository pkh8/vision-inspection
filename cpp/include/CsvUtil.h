#pragma once

#include <filesystem>
#include <string>

// CSV(UTF-8) 기록용 공통 함수
namespace csv
{
    // 경로/파일명을 UTF-8 문자열로 변환 (Windows의 path.string()은 ANSI 코드페이지)
    inline std::string toUtf8(const std::filesystem::path& path)
    {
        const auto text = path.u8string();
        return std::string(text.begin(), text.end());
    }

    // 쉼표, 따옴표, 줄바꿈이 있는 값만 따옴표로 감싼다.
    inline std::string escape(const std::string& value)
    {
        if (value.find_first_of(",\"\r\n") == std::string::npos)
        {
            return value;
        }

        std::string quoted = "\"";
        for (const char ch : value)
        {
            if (ch == '"')
            {
                quoted += '"';
            }
            quoted += ch;
        }
        quoted += '"';
        return quoted;
    }
}
