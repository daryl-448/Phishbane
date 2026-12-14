"""Exercise the installed MV3 UI on loopback, independent of private model inputs."""

import re


def test_warning_controls_and_pause(capture_server, playwright_session, tmp_path, unpacked_extension):
    ext = unpacked_extension
    ctx = playwright_session.chromium.launch_persistent_context(
        tmp_path, channel="chromium", headless=True,
        args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}"],
    )
    try:
        sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
        root = sw.url.removesuffix("background.js")
        assert sw.evaluate("typeof self.__antiphishLog") == "undefined"
        sw.evaluate("""() => {
          self.scores = 0;
          chrome.offscreen.hasDocument = async () => true;
          chrome.runtime.sendMessage = async msg => {
            self.scores++;
            return {risk: 2, threshold: 1};
          };
        }""")
        page = ctx.new_page()
        page.set_default_timeout(6000)
        url = capture_server.url + "/login.html?private=query#test"
        page.goto(url)
        page.wait_for_url(re.compile(r"chrome-extension://.*/warning.html#"))
        assert page.url.startswith(root) and "private" not in page.url
        assert page.locator("#origin").inner_text() == capture_server.url
        warning = page.url
        page.reload()
        page.get_by_text("Continue anyway").click()
        page.wait_for_url(url)
        assert sw.evaluate("chrome.storage.local.get()") == {"allow:" + capture_server.url: True}
        assert sw.evaluate("chrome.storage.session.get()") == {}
        page.reload()
        page.focus("#password")
        page.wait_for_timeout(600)
        assert page.url == url and sw.evaluate("self.scores") == 1

        # A stale or duplicated warning URL cannot grant exceptions.
        page.goto(warning)
        page.get_by_text("This warning has expired", exact=False).wait_for()
        assert page.locator("#continue").is_hidden()
        page.goto(root + "popup.html")
        page.get_by_text("Remove").click()
        page.get_by_text("No sites allowed").wait_for()
        page.get_by_role("switch").uncheck()
        page.get_by_text("Protection paused").wait_for()
        page.goto(url)
        page.wait_for_timeout(600)
        assert sw.evaluate("self.scores") == 1
        page.goto(root + "popup.html")
        page.get_by_role("switch").check()
        page.get_by_text("Protection on").wait_for()
        page.goto(url)
        page.get_by_text("Leave site").click()
        page.wait_for_url("about:blank")
        assert sw.evaluate("chrome.storage.session.get()") == {}
        assert sw.evaluate("chrome.storage.local.get()") == {"paused": False}
    finally:
        ctx.close()
