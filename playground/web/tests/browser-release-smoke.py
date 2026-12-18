"""Run against a staged or hosted release with real artifacts using Playwright."""
import argparse
import re
import tempfile

from playwright.sync_api import expect, sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('url')
parser.add_argument('--browser', help='Chromium-compatible executable')
parser.add_argument('--full', action='store_true', help='Also check INT8, Compare and the full workspace')
parser.add_argument('--case', choices=('all', 'normal', 'degraded'), default='all')
args = parser.parse_args()
origin = args.url.rstrip('/')
weights = '**/resolve/**/model.onnx.data'


def load(page, precision):
    selection = page.locator('.model-gate').get_by_label('Weight precision')
    expect(selection.locator(f'option[value="{precision}"]')).to_be_enabled()
    selection.select_option(precision)
    page.get_by_role('button', name=re.compile('^(Download model|Load cached model)$')).click()
    expect(page.get_by_role('dialog')).to_contain_text('MB')
    page.get_by_role('button', name='Download', exact=True).click()


def ready(page, precision):
    try:
        expect(page.get_by_role('button', name=re.compile('Ready.*' + precision.upper()))).to_be_visible(timeout=300_000)
    except AssertionError:
        print(f'Load status: {page.locator(".runtime-pill").inner_text()}', flush=True)
        print(f'Visible errors: {page.get_by_role("alert").all_text_contents()}', flush=True)
        raise


def generate(page, precision):
    page.get_by_role('checkbox', name='Calculator').uncheck()
    page.locator('#prompt').fill('The capital of France is')
    send = page.get_by_role('button', name=re.compile('^Send'))
    expect(send).to_be_enabled()
    send.click()
    output = page.locator('.transcript').get_by_text(re.compile(r'native.*' + precision.upper() + r' weights.*[1-9]\d* tok')).last
    expect(output).to_be_visible(timeout=90_000)
    answer = page.locator('.transcript .turn').last.locator('.output-text').first
    expect(answer).not_to_be_empty()
    print(f'Real Final {precision.upper()} neural generation passed', flush=True)


def routes(page):
    for route in ('/', '/playground', '/compare', '/models', '/research', '/about',
                  '/playground/settings', '/compare/settings'):
        assert page.goto(origin + route).ok
        assert page.reload().ok
        expect(page.locator('main h1').first).to_be_attached()
    page.goto(origin + '/research')
    expect(page.get_by_role('heading', name='Experimental coverage')).to_be_visible()
    page.goto(origin + '/models')
    expect(page.get_by_text(re.compile(r'68 approved browser artifacts'))).to_be_visible()
    page.set_viewport_size({'width': 390, 'height': 844})
    page.goto(origin + '/playground')
    expect(page.locator('.model-gate').get_by_label('Weight precision')).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
    page.set_viewport_size({'width': 1440, 'height': 900})
    print('Direct routes, refresh, research, models and mobile layout passed', flush=True)


def normal(context):
    page = context.pages[0]
    errors = []
    page.on('pageerror', lambda error: errors.append(type(error).__name__))
    if args.full:
        routes(page)
    for precision in (('fp32', 'int8') if args.full else ('fp32',)):
        page.goto(origin + '/playground')
        load(page, precision)
        ready(page, precision)
        expect(page.get_by_role('alert')).to_have_count(0)
        generate(page, precision)
    if args.full:
        page.get_by_role('checkbox', name='Calculator').check()
        page.locator('#prompt').fill('What is 37 × 24?')
        page.get_by_role('button', name=re.compile('^Send')).click()
        expect(page.locator('.transcript .computed').get_by_text('37 × 24 = 888', exact=True)).to_be_visible()
        page.get_by_role('button', name='Clear', exact=True).click()
        expect(page.locator('.transcript .turn')).to_have_count(0)
        page.get_by_role('button', name='Toggle sessions').click()
        page.get_by_role('button', name='+ New', exact=True).click()
        expect(page.locator('.session-row.selected')).to_contain_text('New session')
        page.get_by_role('checkbox', name='Calculator').uncheck()
        page.locator('#prompt').fill('Once upon a time')
        page.get_by_role('button', name=re.compile('^Send')).click()
        page.get_by_role('button', name='Stop', exact=True).click()
        expect(page.get_by_role('button', name=re.compile('^Ready'))).to_be_visible()
        page.get_by_role('button', name=re.compile('^Ready')).click()
        page.get_by_role('button', name='Unload', exact=True).click()
        expect(page.get_by_role('button', name='No model loaded')).to_be_visible()
        print('Sessions, calculator, generation cancellation and unload passed', flush=True)
        page.goto(origin + '/compare')
        page.get_by_label('Compare by').select_option('Custom')
        panes = page.locator('.compare-pane')
        expect(panes.nth(1).get_by_label('Model')).to_have_value('base')
        panes.nth(0).get_by_role('button', name='Edit config').click()
        page.get_by_label('Weight precision').select_option('int4')
        page.get_by_role('button', name=re.compile('^B ·')).click()
        expect(page.get_by_label('Weight precision')).to_have_value('fp32')
        page.get_by_label('Weight precision').select_option('int4')
        page.get_by_label('Max new tokens', exact=True).fill('8')
        page.get_by_role('button', name='Back to workspace').click()
        expect(panes.nth(0)).to_contain_text('max 96')
        expect(panes.nth(1)).to_contain_text('max 8')
        page.get_by_label('Shared prompt').check()
        page.get_by_role('textbox', name='Shared prompt').fill('The next number after one is')
        page.get_by_role('button', name='Run comparison').click()
        page.get_by_role('button', name='Run A then B').click()
        expect(page.get_by_text('A complete · B complete')).to_be_visible(timeout=300_000)
        for pane in (panes.nth(0), panes.nth(1)):
            expect(pane.get_by_text(re.compile('native.*INT4 weights'))).to_be_visible()
        print('Real Final versus Base Compare with independent settings passed', flush=True)
        page.get_by_role('button', name=re.compile('^Ready')).click()
        dialog = page.get_by_role('dialog', name='Runtime status')
        dialog.get_by_role('button', name='Clear cache', exact=True).click()
        expect(dialog.get_by_text('0 cached identities')).to_be_visible()
        expect(page.get_by_role('button', name='No model loaded')).to_be_visible()
        print('Persistent cache clearing passed', flush=True)
    assert not errors, errors


def degraded(browser):
    context = browser.new_context(viewport={'width': 1440, 'height': 900})
    context.add_init_script("""Object.defineProperty(window, 'caches', {
      get() { throw new DOMException('Browser storage disabled for the test', 'SecurityError'); }
    });""")
    page = context.new_page()
    errors = []
    page.on('pageerror', lambda error: errors.append(type(error).__name__))
    blocked = []
    graphs = []
    page.on('request', lambda request: graphs.append(True)
            if '/resolve/' in request.url and request.url.split('?')[0].endswith('/model.onnx') else None)

    def offline(route):
        blocked.append(route.request.resource_type)
        route.abort('namenotresolved')

    page.route(weights, offline)
    page.goto(origin + '/playground')
    load(page, 'int4')
    expect(page.locator('.load-progress')).to_contain_text('Retrying download')
    page.locator('.load-progress').get_by_role('button', name='Cancel').click()
    expect(page.get_by_role('button', name='Resume loading')).to_be_enabled()
    assert len(blocked) < 3
    blocked.clear()
    page.get_by_role('button', name='Resume loading').click()
    expect(page.get_by_role('alert')).to_have_count(1)
    expect(page.get_by_role('alert')).to_contain_text('Check your connection and retry')
    assert len(blocked) == 3
    page.unroute(weights, offline)
    transient = []

    def interrupt_once(route):
        if not transient:
            transient.append(True)
            route.abort('connectionreset')
        else:
            route.continue_()

    page.route(weights, interrupt_once)
    page.get_by_role('button', name='Retry', exact=True).click()
    ready(page, 'int4')
    assert transient and len(graphs) == 1, 'A verified graph was downloaded again during retry'
    expect(page.get_by_role('alert')).to_have_count(0)
    notice = page.locator('.storage-notice')
    expect(notice).to_contain_text('Model ready. Browser storage is unavailable')
    generate(page, 'int4')
    notice.get_by_role('button', name='Dismiss').click()
    expect(notice).to_have_count(0)
    page.get_by_role('button', name=re.compile('^Ready')).click()
    page.get_by_role('button', name='Clear cache', exact=True).click()
    expect(notice).to_contain_text('could not be checked or cleared')
    expect(page.get_by_role('alert')).to_have_count(0)
    assert not errors, errors
    context.close()
    print('Cancellation, exhausted retries, single alert, recovery and private storage fallback passed', flush=True)


with sync_playwright() as playwright:
    launch = {'headless': True, 'executable_path': args.browser}
    if args.case in ('all', 'normal'):
        with tempfile.TemporaryDirectory() as profile:
            persistent = playwright.chromium.launch_persistent_context(
                profile, viewport={'width': 1440, 'height': 900}, **launch
            )
            try:
                normal(persistent)
            finally:
                persistent.close()
    if args.case in ('all', 'degraded'):
        browser = playwright.chromium.launch(**launch)
        try:
            degraded(browser)
        finally:
            browser.close()
