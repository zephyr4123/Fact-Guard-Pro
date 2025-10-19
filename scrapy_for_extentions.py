import trafilatura
import requests
from bs4 import BeautifulSoup


ZENROWS_API_KEY = "97b9d0b56b00bf4cfeb8d7f4aa134c1424b30ec8"


def fetch_html_with_zenrows(url: str, js_render=False, timeout=30):
    """
    使用 ZenRows 抓取网页 HTML
    :param url: 目标网页 URL
    :param js_render: 是否启用 JavaScript 渲染（动态页面用 True）
    :param timeout: 超时设置
    """
    params = {
        "url": url,
        "apikey": ZENROWS_API_KEY,
    }

    # 如果是JS渲染的网站，打开 ZenRows 的 js_render
    if js_render:
        params["js_render"] = "true"

    resp = requests.get("https://api.zenrows.com/v1/", params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def extract_main_text(html: str):
    """
    提取网页正文(适合新闻页/Text-RAG)
    """
    text = trafilatura.extract(html, include_comments=False, include_tables=False)
    return text


def extract_meta_info(html: str):
    """
    自动提取标题/时间/来源(基础增强, 适配常见新闻类结构)
    """
    soup = BeautifulSoup(html, "lxml")
    meta = {}

    # title
    title = soup.find("h1") or soup.find("title")
    meta["title"] = title.get_text(strip=True) if title else None

    # 来源 / Publisher
    source = soup.find(string=lambda x: x and "来源" in x)
    meta["source"] = source.strip().replace("来源：", "") if source else None

    # 发布时间
    time_meta = soup.find("meta", {"property": "article:published_time"}) \
               or soup.find("meta", {"name": "pubdate"})
    meta["publish_time"] = time_meta["content"] if time_meta and time_meta.has_attr("content") else None

    return meta


def extract_for_llm(url: str, js_render=False):
    """
    ✅ 主函数: ZenRows 抓网页 → 提取结构化信息
    """
    html = fetch_html_with_zenrows(url, js_render=js_render)
    content = extract_main_text(html)
    meta = extract_meta_info(html)

    return {
        "url": url,
        "title": meta.get("title"),
        "source": meta.get("source"),
        "publish_time": meta.get("publish_time"),
        "content": content,
    }


if __name__ == "__main__":
    test_url = "https://news.ifeng.com/c/8nYCKGQLk1V"
    result = extract_for_llm(test_url)
    print(result)