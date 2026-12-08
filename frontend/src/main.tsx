import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { createBrowserRouter, RouterProvider } from 'react-router-dom'
import Layout from './components/Layout'
import { ToastProvider } from './components/ui'
import './index.css'
import Home from './pages/Home'
import JobPage from './pages/JobPage'
import NewBatch from './pages/NewBatch'
import Review from './pages/Review'
import Rubrics from './pages/Rubrics'
import { AppStateProvider } from './state'

// Screens: Batches (home) → New batch (rubric, scripts, start) → Job progress → Review & export.
const router = createBrowserRouter([
  {
    element: <Layout />,
    children: [
      { path: '/', element: <Home /> },
      { path: '/new', element: <NewBatch /> },
      { path: '/rubrics', element: <Rubrics /> },
      { path: '/jobs/:jobId', element: <JobPage /> },
      { path: '/review/:runId', element: <Review /> },
    ],
  },
])

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ToastProvider>
      <AppStateProvider>
        <RouterProvider router={router} />
      </AppStateProvider>
    </ToastProvider>
  </StrictMode>,
)
