import { createRoot } from 'react-dom/client';
import { Laboratorio } from './Laboratorio';

const raiz = document.getElementById('raiz');
if (!raiz) throw new Error('elemento raiz ausente: #raiz');
createRoot(raiz).render(<Laboratorio />);
