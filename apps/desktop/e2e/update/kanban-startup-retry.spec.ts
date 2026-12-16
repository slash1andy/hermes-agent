import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { waitForInteractive } from '../core/harness'
import { closeQuietly, launchInstalledApp, REPO_ROOT, startInstallSession, UPDATE_ROOT } from './harness'

function refuseOverrides(env: NodeJS.ProcessEnv): void {
  if (env.HERMES_DELEGATED_CHILD_CONTEXT || Object.keys(env).some(key => key.startsWith('HERMES_KANBAN_'))) {
    throw new Error('Kanban recovery refuses delegated authority and Kanban overrides')
  }
}

test('keyboard recovery resets the startup retry streak in the packaged install', async () => {
  refuseOverrides(process.env)
  const root = path.resolve(UPDATE_ROOT)
  const runnerTemp = process.env.RUNNER_TEMP
  const localRoot = path.dirname(root) === fs.realpathSync(os.tmpdir()) && path.basename(root).startsWith('hdu-e2e')
  const runnerRoot = runnerTemp && root === path.join(fs.realpathSync(runnerTemp), 'hdu')
  if (root !== UPDATE_ROOT || (!localRoot && !runnerRoot) || fs.realpathSync(root) !== root) {
    throw new Error('update root must be a non-symlink hdu-e2e* under OS temp or hdu under RUNNER_TEMP')
  }
  const session = await startInstallSession()
  const { facts, env } = session
  let app: Awaited<ReturnType<typeof launchInstalledApp>>['app'] | undefined
  try {
    refuseOverrides(facts.env)
    refuseOverrides(env)
    expect(facts.sandboxRoot).toBe(path.join(root, 'sb'))
    expect(facts.home).toBe(path.join(facts.sandboxRoot, 'home'))
    expect(facts.hermesHome).toBe(path.join(facts.home, '.hermes'))
    expect(facts.checkout).toBe(path.join(facts.hermesHome, 'hermes-agent'))
    const fixture = (action: string, id?: string) => {
      const result = spawnSync(process.env.HERMES_E2E_PYTHON || 'python3', [
        path.join(REPO_ROOT, 'apps/desktop/e2e/update/kanban-startup-retry-fixture.py'),
        facts.sandboxRoot, root, action, ...(id ? [id] : [])
      ], {
        cwd: facts.checkout,
        env: { ...facts.env, PYTHONPATH: facts.checkout, ...(runnerTemp ? { RUNNER_TEMP: runnerTemp } : {}) },
        encoding: 'utf8', timeout: 60_000
      })
      expect(result.status, `${action}: ${result.error ?? result.stderr}`).toBe(0)
      expect(result.stdout.trim(), `${action}: no fixture result (${result.stderr.trim()})`).not.toBe('')
      return JSON.parse(result.stdout.trim()) as { id: string; status: string; recovered: boolean; parks: number; runs: number; notifications: string[] }
    }

    const seeded = fixture('seed')
    expect(seeded).toMatchObject({ status: 'blocked', parks: 1, runs: 2 })
    expect(seeded.notifications).toHaveLength(1)
    const launched = await launchInstalledApp(facts, env, { requireSandbox: true })
    app = launched.app
    const { page } = launched
    await waitForInteractive(app, page, 180_000)
    await page.evaluate(() => localStorage.setItem('hermes.desktop.pluginDecisions.v2', JSON.stringify({ kanban: true })))
    await page.reload()
    await waitForInteractive(app, page, 180_000)
    await page.getByText('Kanban', { exact: true }).first().click()
    const card = page.getByRole('button', { name: 'Recovery keyboard task', exact: true })
    await expect(card).toBeVisible()
    await page.getByRole('button', { name: 'Collapse Blocked', exact: true }).focus()
    await page.keyboard.press('Tab')
    await expect(card).toBeFocused()
    await page.keyboard.press('Enter')
    const dialog = page.getByRole('dialog')
    await expect(dialog).toBeVisible()
    await dialog.getByRole('button', { name: 'Blocked', exact: true }).press('Enter')
    await page.getByRole('menuitem', { name: 'Todo', exact: true }).press('Enter')
    await expect(dialog.getByRole('button', { name: 'Todo', exact: true })).toBeVisible()
    await expect.poll(() => fixture('inspect', seeded.id).recovered, { timeout: 30_000 }).toBe(true)
    expect(fixture('tick', seeded.id)).toMatchObject({ status: 'ready', recovered: true, parks: 1, runs: 2 })
    expect(fixture('attempt', seeded.id)).toMatchObject({ status: 'ready', parks: 1, runs: 3, notifications: [] })
    const second = fixture('attempt', seeded.id)
    expect(second).toMatchObject({ status: 'blocked', parks: 2, runs: 4 })
    expect(second.notifications).toHaveLength(1)
  } finally {
    if (app) await closeQuietly(app)
    await session.close()
  }
})
