import js from '@eslint/js'
import tseslint from 'typescript-eslint'
import reactHooks from 'eslint-plugin-react-hooks'
import react from 'eslint-plugin-react'

/**
 * Type-aware linting across the three TS projects (node, web, test).
 *
 * `tsc` already enforces the strict flags in the tsconfigs; this config adds the
 * checks a type-checker cannot make — the Rules of Hooks and effect-dependency
 * correctness in the renderer, and unhandled-promise / misused-promise detection
 * in the main process, where a dropped rejection would silently lose an IPC
 * reply.
 */
export default tseslint.config(
  {
    ignores: [
      'out/**',
      'dist/**',
      'node_modules/**',
      'test-results/**',
      // The bundled app-icon generator.
      '.app-icon/**',
      'resources/**',
      '*.tsbuildinfo'
    ]
  },
  js.configs.recommended,
  ...tseslint.configs.recommendedTypeChecked,
  {
    languageOptions: {
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname
      }
    }
  },
  {
    files: ['**/*.{ts,tsx}'],
    plugins: { 'react-hooks': reactHooks, react },
    settings: { react: { version: 'detect' } },
    rules: {
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'error',
      'react/jsx-key': 'error',
      'react/no-unstable-nested-components': 'error',
      // The strict tsconfigs already reject implicit `any`; these keep an
      // explicit one from being reintroduced.
      '@typescript-eslint/no-explicit-any': 'error',
      '@typescript-eslint/no-unnecessary-condition': 'off',
      // `void promise` is the codebase's deliberate fire-and-forget marker.
      '@typescript-eslint/no-floating-promises': ['error', { ignoreVoid: true }],
      '@typescript-eslint/no-misused-promises': [
        'error',
        { checksVoidReturn: { attributes: false } }
      ],
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' }
      ],
      // An `async` function with no `await` is how you satisfy a
      // Promise-returning contract — the preload bridge's shape, a store action
      // whose siblings are async. The rule cannot tell that from an oversight.
      '@typescript-eslint/require-await': 'off'
    }
  },
  {
    // Test doubles stringify arbitrary fixture payloads and Playwright's
    // `async ({}) =>` fixture destructuring is its documented signature.
    files: ['tests/**/*.{ts,tsx}'],
    rules: {
      '@typescript-eslint/no-base-to-string': 'off',
      '@typescript-eslint/no-unnecessary-type-assertion': 'off',
      'no-empty-pattern': 'off'
    }
  },
  {
    // Plain-JS build config lives outside every tsconfig project, so the type-aware rules have no program to consult.
    files: ['**/*.{js,mjs,cjs}'],
    extends: [tseslint.configs.disableTypeChecked],
    languageOptions: { parserOptions: { projectService: false } }
  },
  {
    // The `.mjs` test fixtures are Node scripts, so they need the Node globals the default does not carry.
    files: ['tests/fixtures/**/*.mjs'],
    languageOptions: {
      globals: {
        console: 'readonly',
        process: 'readonly',
        setTimeout: 'readonly',
        clearTimeout: 'readonly',
        setInterval: 'readonly',
        clearInterval: 'readonly',
        Buffer: 'readonly'
      }
    }
  }
)
