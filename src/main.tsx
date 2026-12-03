import React from 'react';
import ReactDOM from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import App from './App';
import { BackendProvider } from './state/backend';
import { CaseProvider } from './state/cases';
import './styles/app.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <BrowserRouter>
      <BackendProvider>
        <CaseProvider>
          <App />
        </CaseProvider>
      </BackendProvider>
    </BrowserRouter>
  </React.StrictMode>,
);
