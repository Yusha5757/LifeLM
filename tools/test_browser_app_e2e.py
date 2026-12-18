"""Opt-in real local browser test against the private preview (not a hosted test).
Requires owner-provided verified Final export, Python Playwright, and browser binaries.
No credentials, public uploads, or changes to the original repository.
"""
import argparse,json,re
from pathlib import Path
from playwright.sync_api import sync_playwright,expect

def main():
 p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:5175');p.add_argument('--browser',choices=['chromium','firefox','webkit'],default='chromium');p.add_argument('--executable');p.add_argument('--output',required=True);a=p.parse_args()
 if not re.fullmatch(r'http://127\.0\.0\.1:\d+',a.url):raise ValueError('Only loopback private preview supported')
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);report={'scope':'real browser + private owner-provided artifacts; no hosted verification','browser':a.browser,'checks':[],'errors':[]}
 def passed(name):report['checks'].append(name);print('PASS:',name,flush=True)
 with sync_playwright() as pw:
  browser=getattr(pw,a.browser).launch(headless=True,**({'executable_path':a.executable} if a.executable else {}));page=browser.new_page(viewport={'width':1440,'height':900});page.set_default_timeout(120000);page.on('pageerror',lambda e:report['errors'].append(str(e)));page.on('console',lambda m:report['errors'].append(m.text) if m.type=='error' else None)
  try:
   page.goto(a.url+'/playground');prompt=page.locator('#prompt');prompt.fill('What is 37 × 24?');page.get_by_role('button',name='Send →').click();expect(page.get_by_text('37 × 24 = 888',exact=True)).to_be_visible();passed('deterministic calculator result')
   page.get_by_role('button',name='Open inference settings').click();expect(page.get_by_role('heading',name='Inference settings')).to_be_visible();page.get_by_role('tab',name='Config').focus();page.keyboard.press('ArrowRight');expect(page.get_by_role('tab',name='Effective')).to_have_attribute('aria-selected','true');page.get_by_role('tab',name='Config').click();page.locator('.settings-workspace input[type=file]').first.set_input_files({'name':'config.json','mimeType':'application/json','buffer':json.dumps({'format':'lifelm-config/1','config':{'max_new_tokens':16}}).encode()});expect(page.get_by_text('Imported verified settings')).to_be_visible();page.get_by_role('button',name='Back to workspace').click();expect(page.get_by_text('37 × 24 = 888',exact=True)).to_be_visible();page.get_by_role('button',name='Open inference settings').click();page.get_by_role('tab',name='Effective').click();passed('settings navigation, keyboard and retained transcript')
   page.get_by_role('button',name='Back to workspace').click();page.get_by_role('button',name='Initialize model').click();expect(page.get_by_role('button',name=re.compile('Ready.*FCL-03 Final'))).to_be_visible(timeout=240000);prompt.fill('The capital of France is');page.get_by_role('button',name='Send →').click();expect(page.get_by_text(re.compile('Response complete, (?!cancelled)'))).to_have_count(1,timeout=90000);expect(page.locator('.turn').filter(has_text='LIFELM').last).to_be_visible();passed('real integrated browser generation')
   page.get_by_role('button',name='Open inference settings').click();page.get_by_role('tab',name='Config').click();page.locator('.settings-workspace input[type=file]').first.set_input_files({'name':'stop.json','mimeType':'application/json','buffer':json.dumps({'format':'lifelm-config/1','config':{'max_new_tokens':160,'allowed_tokens':[65],'eos_stopping':False,'repetition_guard':False}}).encode()});expect(page.get_by_text('Imported verified settings')).to_be_visible();page.get_by_role('button',name='Back to workspace').click();prompt.fill('Continue with letters');page.get_by_role('button',name='Send →').click();page.get_by_role('button',name='Stop',exact=True).click();expect(page.get_by_text('Response complete, cancelled')).to_have_count(1);expect(page.get_by_role('button',name=re.compile('Ready.*FCL-03 Final'))).to_be_visible();passed('cooperative cancellation retains loaded model')
   page.get_by_role('button',name='Open inference settings').click();page.get_by_role('tab',name='Config').click();page.get_by_role('button',name='Reset all').click();page.get_by_role('button',name='Back to workspace').click();prompt.fill('Hello');page.get_by_role('button',name='Send →').click();expect(page.get_by_text(re.compile('Response complete, (?!cancelled)'))).to_have_count(1,timeout=90000);passed('generation after stop')
   page.goto(a.url+'/compare');expect(page.get_by_role('combobox',name='Compare by')).to_have_value('Configuration');page.get_by_role('textbox',name='Shared prompt').fill('Hello');page.get_by_role('button',name='Run comparison').click();page.get_by_role('button',name='Run A then B').click();expect(page.get_by_text('A complete · B complete',exact=True)).to_be_visible(timeout=240000);passed('single-model configuration comparison')
   for route,title in [('/playground/settings','Inference settings'),('/compare/settings','Inference settings'),('/models','Models'),('/research','Research'),('/about','About LifeLM')]:
    page.goto(a.url+route);expect(page.get_by_role('heading',name=title,exact=True).first).to_be_visible();page.reload();expect(page.get_by_role('heading',name=title,exact=True).first).to_be_visible();passed('hard refresh '+route)
   page.set_viewport_size({'width':390,'height':844});page.goto(a.url+'/playground/settings');expect(page.get_by_role('heading',name='Inference settings')).to_be_visible();assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1');page.screenshot(path=str(out/'mobile-settings.png'));passed('mobile viewport settings overflow check (desktop engine emulation, not physical phone)')
   assert not report['errors'],report['errors'];report['status']='passed'
  except Exception as e:
   report['status']='failed';report['failure']=str(e);page.screenshot(path=str(out/'failure.png'));raise
  finally:
   (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');browser.close()
if __name__=='__main__':main()
