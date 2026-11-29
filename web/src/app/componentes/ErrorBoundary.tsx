import { Component, type ReactNode } from 'react';

interface EstadoBorda {
  erro: Error | null;
}

/** Mural de falha de render: um bug de UI nunca deixa a tela BRANCA — mostra o erro
 *  e um botão de recarregar (o restante do app continua no DOM). */
export class ErrorBoundary extends Component<{ children: ReactNode }, EstadoBorda> {
  state: EstadoBorda = { erro: null };

  static getDerivedStateFromError(erro: Error): EstadoBorda {
    return { erro };
  }

  render(): ReactNode {
    if (this.state.erro) {
      return (
        <section className="cartao">
          <h3>⚠️ Algo quebrou nesta visão</h3>
          <p className="dica">
            Erro: <code>{this.state.erro.message}</code>
          </p>
          <p className="dica">
            Se persistir, confira se a API está na versão atual — reinicie com <code>node dev.mjs</code> e
            recarregue a página.
          </p>
          <button onClick={() => this.setState({ erro: null })}>↺ tentar de novo</button>
        </section>
      );
    }
    return this.props.children;
  }
}